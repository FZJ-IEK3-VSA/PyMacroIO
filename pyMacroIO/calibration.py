"""Optional static baseline calibration: re-base an IO data dict to scenario targets."""

from __future__ import annotations

import copy
import logging
import numbers
import os
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import ModelConfig
from .model import InputOutputModel

logger = logging.getLogger(__name__)

FD_KEYS = ("cons_vec", "gov_vec", "inv_vec", "invnt_vec", "exp_vec")
FD_NAMES = ("consumption", "government", "investment", "inventories", "exports")
_TARGETABLE_FD = ("government", "investment", "exports")
_UNBOUNDED = 50.0          # log-bound standing for "no bound"; a scale reaching it is a failure
_VACUOUS = 1e-12           # a normalised row below this holds identically
_RANK_COND = 1e12
_IMPLIED = 1e-10
_TARGET_RTOL = 1e-8
_DRIFT_PERIODS = 12
_DRIFT_WARN = 1e-6


# Public types
class CalibrationError(ValueError):
    """Raised when a calibration cannot be carried out or verified."""


@dataclass(frozen=True, eq=False)
class VAShareTarget:
    """Value-added share of a sector group in its region: a factor on the base, or the share."""

    sectors: Any
    factor: float | None = None
    share: float | None = None


@dataclass(frozen=True, eq=False)
class OutputTarget:
    """Gross output of a sector group: a factor on base output, or its share of a parent group."""

    sectors: Any
    factor: float | None = None
    share: float | None = None
    within: Any = None


@dataclass(frozen=True)
class FinalDemandTarget:
    """Government, investment or exports of a region relative to its GDP: a factor, or the ratio."""

    category: str
    region: str | None = None
    factor: float | None = None
    ratio: float | None = None


@dataclass
class StaticCalibrationResult:
    """A re-based data dict with the scales that produced it and the diagnostics of the solve."""

    data: dict
    A: np.ndarray
    scales: np.ndarray
    technology_scales: np.ndarray | None
    output_factor: np.ndarray
    gdp_base: np.ndarray
    gdp_calibrated: np.ndarray
    diagnostics: dict

    def save(self, path: str | os.PathLike) -> None:
        """Write the data dict as a pickle that ModelConfig(data_path=path) loads."""
        with open(path, "wb") as fh:
            pickle.dump(self.data, fh, protocol=pickle.HIGHEST_PROTOCOL)


# Internal containers
@dataclass
class _Accounts:
    data: dict
    cfg: ModelConfig
    model: Any
    N: int
    R: int
    region_map: np.ndarray
    region_sector_indices: list
    region_labels: list
    sector_labels: list
    x0: np.ndarray
    Z0: np.ndarray
    A: np.ndarray
    imp_share: np.ndarray
    l0: np.ndarray
    cap0: np.ndarray
    tax0: np.ndarray
    profits0: np.ndarray
    F0: np.ndarray
    gdp0: np.ndarray
    cons0: np.ndarray
    inc0: np.ndarray
    active: np.ndarray


@dataclass
class _Technology:
    A: np.ndarray
    imp_share: np.ndarray
    l: np.ndarray
    cap: np.ndarray
    tax: np.ndarray
    prof: np.ndarray
    v: np.ndarray
    e: np.ndarray
    notes: list = field(default_factory=list)   # warnings from preparing the technology


@dataclass
class _Spec:
    kind: str                 # gdp | va_share | output | output_share | household | final_demand
    row_kind: str
    region: int = -1
    mask: np.ndarray | None = None
    parent: np.ndarray | None = None
    category: int = -1
    value: float = 1.0        # sigma, phi or rho
    base: float = float("nan")
    target: float = float("nan")
    report: str | None = None  # kind in diagnostics["targets"]
    index: int | None = None   # position in the user's targets


@dataclass
class _Resolved:
    g: np.ndarray
    gdp_targeted: np.ndarray
    specs: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    implied: list = field(default_factory=list)   # dropped rows implied by the identities


@dataclass
class _Row:
    kind: str
    b: np.ndarray             # coefficient on gross output of each sector
    fd: list                  # (category, buyer region, coefficient) on final-demand cells
    norm: float
    h: float


# Small helpers
def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros(np.broadcast(num, den).shape, dtype=np.float64)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _lift(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    return a[:, np.newaxis] if a.ndim == 1 else a


def _select(acc: _Accounts, sectors: Any, what: str) -> np.ndarray:
    """Resolve a sector selection (indices, exact labels or a boolean mask) to a boolean mask."""
    def bad(msg: str) -> CalibrationError:
        return CalibrationError(f"invalid sector selection for {what}: {msg}")

    if isinstance(sectors, np.ndarray) and sectors.dtype == np.bool_:
        if sectors.shape != (acc.N,):
            raise bad(f"boolean mask must have shape ({acc.N},); got {sectors.shape}")
        if not sectors.any():
            raise bad("empty selection")
        return sectors.copy()
    if isinstance(sectors, (str, bytes)) or not isinstance(sectors, (Sequence, np.ndarray)):
        raise bad("expected a sequence of indices, a sequence of labels, or a boolean array")
    if isinstance(sectors, np.ndarray) and sectors.ndim != 1:
        raise bad(f"an array must be one-dimensional; got {sectors.ndim} dimension(s)")
    items = list(sectors)
    if len(items) == 0:
        raise bad("empty selection")
    mask = np.zeros(acc.N, dtype=bool)
    if all(isinstance(it, numbers.Integral) and not isinstance(it, (bool, np.bool_)) for it in items):
        for it in items:
            idx = int(it)
            if idx < 0 or idx >= acc.N:
                raise bad(f"index {idx} out of range [0, {acc.N - 1}]")
            if mask[idx]:
                raise bad(f"index {idx} given twice")
            mask[idx] = True
        return mask
    if all(isinstance(it, str) for it in items):
        labels = list(acc.sector_labels)
        for it in items:
            hits = [k for k, lbl in enumerate(labels) if lbl == it]
            if len(hits) == 0:
                raise bad(f"label {it!r} not found")
            if len(hits) > 1:
                raise bad(f"label {it!r} is ambiguous ({len(hits)} sectors carry it)")
            if mask[hits[0]]:
                raise bad(f"label {it!r} given twice")
            mask[hits[0]] = True
        return mask
    raise bad("mix of types, or Python booleans; use a numpy boolean array for a mask")


def _single_region(acc: _Accounts, mask: np.ndarray, what: str) -> int:
    regions = np.unique(acc.region_map[mask])
    if len(regions) != 1:
        raise CalibrationError(
            f"{what}: the sectors must lie in a single region; got regions "
            f"{[acc.region_labels[int(r)] for r in regions]}"
        )
    return int(regions[0])


def _sector_vector(acc: _Accounts, value: Any, name: str) -> np.ndarray:
    """Expand a productivity argument (scalar, {label: factor} or array) to an (N,) vector."""
    if value is None:
        return np.ones(acc.N)
    if _is_real(value):
        out = np.full(acc.N, float(value))
    elif isinstance(value, Mapping):
        out = np.ones(acc.N)
        labels = list(acc.sector_labels)
        for key, val in value.items():
            hits = [k for k, lbl in enumerate(labels) if lbl == key]
            if len(hits) != 1:
                raise CalibrationError(f"{name}: sector label {key!r} not found or ambiguous")
            if not _is_real(val):
                raise CalibrationError(f"{name}: factor for {key!r} must be a number")
            out[hits[0]] = float(val)
    else:
        try:
            out = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CalibrationError(f"{name}: expected a number, a mapping or an array") from exc
        if out.shape != (acc.N,):
            raise CalibrationError(f"{name}: array must have shape ({acc.N},); got {out.shape}")
        out = out.copy()
    if not np.all(np.isfinite(out)) or np.any(out <= 0):
        raise CalibrationError(f"{name}: factors must be finite and positive")
    return out


# Accounts
def _check_signs(sectors: list, regions: list, x0, Z0, F0, l0, cap0, imp0) -> None:
    """Raise on a negative entry in an account that cannot be negative."""
    floor = -1e-12 * max(float(np.max(np.abs(x0))) if x0.size else 0.0, 1e-300)
    accounts = (("intermediate flows", Z0), ("household consumption", F0[0]), ("government", F0[1]),
                ("exports", F0[4]), ("wages", l0), ("capital", cap0), ("imports", imp0))
    for name, arr in accounts:
        if not np.any(arr < floor):
            continue
        idx = np.unravel_index(int(np.argmin(arr)), arr.shape)
        if name == "intermediate flows":
            where = f"from {sectors[idx[0]]!r} to {sectors[idx[1]]!r}"
        elif arr.ndim == 2:
            where = f"sector {sectors[idx[0]]!r}, buyer {regions[idx[1]]!r}"
        else:
            where = f"sector {sectors[idx[0]]!r}"
        raise CalibrationError(
            f"negative entry in {name} ({where}: {arr[idx]:.6g}); negative entries are accepted only in "
            "inventory changes, investment, taxes and profits"
        )


def _read_accounts(data: Any, config: ModelConfig | None = None) -> _Accounts:
    """Read the base accounts through the model's own loader."""
    if isinstance(data, (str, os.PathLike)):
        try:
            with open(data, "rb") as fh:
                data = pickle.load(fh)
        except Exception as exc:
            raise CalibrationError(f"data could not be loaded: {exc}") from exc
    if not isinstance(data, Mapping):
        raise CalibrationError("data could not be loaded: expected a data dict or a path to a pickle")
    cfg = config.clone() if config is not None else ModelConfig()
    cfg.prod_function = "leontief"
    cfg.n_periods = 2
    try:
        model = InputOutputModel(
            n_periods=2, time_frequency=cfg.time_frequency, config=cfg, _data_dict=data
        )
    except Exception as exc:
        raise CalibrationError(f"data could not be loaded: {exc}") from exc

    N, R = int(model.N), int(model.n_regions)
    mats = []
    for key, attr in zip(FD_KEYS, ("cons_vec_r", "gov_vec_r", "inv_vec_r", "invnt_vec_r", "exp_vec_r")):
        m = np.asarray(getattr(model, attr), dtype=np.float64)
        if m.shape != (N, R):
            raise CalibrationError(
                f"invalid final-demand shape: {key} has shape {np.asarray(data[key]).shape}, "
                f"expected ({N},) or ({N}, 1) for one region, or ({N}, {R})"
            )
        mats.append(m.copy())
    F0 = np.stack(mats)
    x0 = np.asarray(model.x0, dtype=np.float64).copy()
    Z0 = np.asarray(model.Z0, dtype=np.float64).copy()
    imp_share = np.asarray(model.imp_share, dtype=np.float64).copy()
    l0 = np.asarray(model.l0, dtype=np.float64).copy()
    cap0 = np.asarray(model.cap0, dtype=np.float64).copy()
    tax0 = np.asarray(model.tax0, dtype=np.float64).copy()
    profits0 = np.asarray(model.profits0, dtype=np.float64).copy()
    for name, arr in (("Z0", Z0), ("final demand", F0), ("l0", l0), ("cap0", cap0), ("tax0", tax0),
                      ("imp0", imp_share), ("profits0", profits0)):
        if not np.all(np.isfinite(arr)):
            raise CalibrationError(f"data could not be loaded: {name} contains non-finite values")
    _check_signs(list(model.sector_labels), list(model.region_labels), x0, Z0, F0, l0, cap0,
                 np.asarray(model.imp0, dtype=np.float64))
    rsi = [np.asarray(J, dtype=np.int64) for J in model.region_sector_indices]
    va0 = x0 - Z0.sum(axis=0) - imp_share * x0
    return _Accounts(
        data=data, cfg=cfg, model=model, N=N, R=R,
        region_map=np.asarray(model.region_map, dtype=np.int64).copy(),
        region_sector_indices=rsi,
        region_labels=list(model.region_labels),
        sector_labels=list(model.sector_labels),
        x0=x0, Z0=Z0, A=np.asarray(model.A, dtype=np.float64).copy(), imp_share=imp_share,
        l0=l0, cap0=cap0, tax0=tax0, profits0=profits0, F0=F0,
        gdp0=np.array([va0[J].sum() for J in rsi]),
        cons0=F0[0].sum(axis=0),
        inc0=np.array([(l0 + profits0)[J].sum() for J in rsi]),
        active=x0 > 0,
    )


# Technology
def _prepare_technology(
    acc: _Accounts,
    new_A: Any = None,
    labour_productivity: Any = None,
    capital_productivity: Any = None,
    closure: str = "proportional",
) -> _Technology:
    """Return per-unit-output coefficients after a given new A and productivity factors."""
    if closure not in ("proportional", "profits"):
        raise CalibrationError(
            f"unknown value_added_closure {closure!r}; use 'proportional' or 'profits'"
        )
    act = acc.active
    l = _safe_div(acc.l0, acc.x0)
    cap = _safe_div(acc.cap0, acc.x0)
    tax = _safe_div(acc.tax0, acc.x0)
    prof = _safe_div(acc.profits0, acc.x0)
    A = acc.A.copy()
    notes: list[str] = []
    if new_A is not None:
        try:
            A_new = np.array(new_A, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CalibrationError("new_A must be a numeric (N, N) array") from exc
        if A_new.shape != (acc.N, acc.N):
            raise CalibrationError(f"new_A must have shape ({acc.N}, {acc.N}); got {A_new.shape}")
        if not np.all(np.isfinite(A_new)) or np.any(A_new < 0):
            raise CalibrationError("new_A must be finite and non-negative throughout")
        col = A_new.sum(axis=0)
        if np.any(col >= 1 + 1e-9):
            j = int(np.argmax(col))
            raise CalibrationError(
                f"new_A column sums must be below 1; column {j} "
                f"({acc.sector_labels[j]}) sums to {col[j]:.6f}"
            )
        if np.any(A_new[~act, :] != 0) or np.any(A_new[:, ~act] != 0):
            raise CalibrationError("new_A must be zero in the rows and columns of sectors with zero output")
        v0 = l + cap + tax + prof
        v1 = np.where(act, 1.0 - col - acc.imp_share, 0.0)
        if closure == "proportional":
            # Where value added is negligible next to its components, profits take the change
            gross = np.abs(l) + np.abs(cap) + np.abs(tax) + np.abs(prof)
            ok = np.abs(v0) > 1e-6 * gross
            f = np.where(ok, _safe_div(v1, np.where(ok, v0, 1.0)), 1.0)
            l, cap, tax, prof = l * f, cap * f, tax * f, prof * f
            prof = prof + np.where(ok, 0.0, v1 - v0)
            large = act & ok & ((f > 1.5) | (f < 1.0 / 1.5))
            if large.any():
                j = int(np.argmax(np.where(large, np.abs(f - 1.0), -1.0)))
                notes.append(
                    f"value_added_closure='proportional' rescales the value-added components of "
                    f"{int(large.sum())} sector(s) by a factor outside [0.67, 1.5] (largest: "
                    f"{acc.sector_labels[j]!r}, x{f[j]:.3g}); consider value_added_closure='profits'"
                )
        else:
            prof = prof + (v1 - v0)
        A = A_new
    lp = _sector_vector(acc, labour_productivity, "labour_productivity")
    kp = _sector_vector(acc, capital_productivity, "capital_productivity")
    l_new, cap_new = l / lp, cap / kp
    prof = prof + (l - l_new) + (cap - cap_new)
    l, cap = l_new, cap_new
    return _Technology(
        A=A, imp_share=acc.imp_share.copy(), l=l, cap=cap, tax=tax, prof=prof,
        v=l + cap + tax + prof, e=l + prof, notes=notes,
    )


# Targets
def _resolve_factor(factor: Any, other: Any, other_name: str, what: str) -> None:
    if (factor is None) == (other is None):
        raise CalibrationError(f"{what}: give exactly one of factor and {other_name}")
    if factor is not None and (not _is_real(factor) or not np.isfinite(factor) or factor <= 0):
        raise CalibrationError(f"{what}: target factor must be a finite positive number; got {factor!r}")
    if other is not None and (not _is_real(other) or not np.isfinite(other)):
        raise CalibrationError(f"{what}: target share must be a finite number; got {other!r}")


def _check_leontief(acc: _Accounts, tech: _Technology) -> None:
    """Raise if I - A has no inverse (a closed loop of sectors without value added or imports)."""
    try:
        probe = np.linalg.solve(np.eye(acc.N) - tech.A, np.ones(acc.N))
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("I - A is singular: the table has no Leontief inverse") from exc
    if not np.all(np.isfinite(probe)):
        raise CalibrationError("I - A is singular: the table has no Leontief inverse")


def _resolve_targets(
    acc: _Accounts,
    gdp_factor: Any,
    targets: Sequence[Any] = (),
    hold_final_demand_ratios: bool = False,
) -> _Resolved:
    """Validate the GDP factors and targets and turn them into row specifications."""
    R, labels = acc.R, list(acc.region_labels)
    g = np.ones(R)
    targeted = np.zeros(R, dtype=bool)
    if _is_real(gdp_factor):
        if not np.isfinite(gdp_factor) or gdp_factor <= 0:
            raise CalibrationError(f"gdp_factor must be finite and positive; got {gdp_factor!r}")
        g[:] = float(gdp_factor)
        targeted[:] = True
    elif isinstance(gdp_factor, Mapping):
        if len(set(labels)) != len(labels):
            raise CalibrationError("gdp_factor: region labels are not unique, so a mapping cannot be used")
        if set(gdp_factor.keys()) != set(labels):
            raise CalibrationError(
                f"gdp_factor must name every region exactly once; regions are {labels}, "
                f"got {list(gdp_factor.keys())}"
            )
        for r, lbl in enumerate(labels):
            val = gdp_factor[lbl]
            if val is None:
                continue
            if not _is_real(val) or not np.isfinite(val) or val <= 0:
                raise CalibrationError(
                    f"gdp_factor for region {lbl!r} must be a finite positive number or None; got {val!r}"
                )
            g[r] = float(val)
            targeted[r] = True
    else:
        raise CalibrationError(
            "gdp_factor must be a positive number or a mapping {region label: factor or None}; "
            f"got {type(gdp_factor).__name__}"
        )
    try:
        targets = [] if targets is None else list(targets)
    except TypeError as exc:
        raise CalibrationError("unknown target: targets must be a sequence of target objects") from exc
    if not targeted.any() and not targets and not hold_final_demand_ratios:
        raise CalibrationError("gdp_factor leaves every region free and no other target is given")
    for r in range(R):
        if targeted[r] and not acc.gdp0[r] > 0:
            raise CalibrationError(
                f"region {labels[r]!r} has non-positive base GDP ({acc.gdp0[r]:.6g}); it cannot be targeted"
            )

    specs: list[_Spec] = []
    for r in range(R):
        if targeted[r]:
            specs.append(_Spec("gdp", f"gdp:{labels[r]}", region=r, value=g[r],
                               base=acc.gdp0[r], target=g[r] * acc.gdp0[r]))
    va0 = acc.x0 - acc.Z0.sum(axis=0) - acc.imp_share * acc.x0
    covered: set[tuple[int, int]] = set()
    for k, tgt in enumerate(targets):
        if isinstance(tgt, VAShareTarget):
            what = f"targets[{k}] (value-added share)"
            mask = _select(acc, tgt.sectors, what)
            r = _single_region(acc, mask, what)
            _resolve_factor(tgt.factor, tgt.share, "share", what)
            base_va = float(va0[mask].sum())
            if not base_va > 0 or not acc.gdp0[r] > 0:
                raise CalibrationError(f"{what}: non-positive base value added ({base_va:.6g})")
            base = base_va / acc.gdp0[r]
            sigma = float(tgt.factor) * base if tgt.factor is not None else float(tgt.share)
            if not 0.0 < sigma < 1.0:
                raise CalibrationError(f"{what}: target share must lie strictly between 0 and 1; got {sigma:.6g}")
            specs.append(_Spec("va_share", f"va_share:{k}", region=r, mask=mask, value=sigma,
                               base=base, target=sigma, index=k, report="va_share"))
        elif isinstance(tgt, OutputTarget):
            what = f"targets[{k}] (output)"
            mask = _select(acc, tgt.sectors, what)
            if tgt.within is None:
                if tgt.share is not None and tgt.factor is None:
                    raise CalibrationError(f"{what}: give exactly one of factor and share; share needs `within`")
                _resolve_factor(tgt.factor, tgt.share, "share", what)
                base = float(acc.x0[mask].sum())
                if not base > 0:
                    raise CalibrationError(f"{what}: non-positive base value of output ({base:.6g})")
                phi = float(tgt.factor)
                specs.append(_Spec("output", f"output:{k}", mask=mask, value=phi,
                                   base=base, target=phi * base, index=k, report="output"))
            else:
                parent = _select(acc, tgt.within, what + " `within`")
                if np.any(mask & ~parent):
                    raise CalibrationError(
                        f"invalid sector selection for {what}: `sectors` must be a subset of `within`"
                    )
                r = _single_region(acc, parent, what)
                _resolve_factor(tgt.factor, tgt.share, "share", what)
                xg, xp = float(acc.x0[mask].sum()), float(acc.x0[parent].sum())
                if not xg > 0 or not xp > 0:
                    raise CalibrationError(f"{what}: non-positive base value of output ({xg:.6g} in {xp:.6g})")
                base = xg / xp
                sigma = float(tgt.factor) * base if tgt.factor is not None else float(tgt.share)
                if not 0.0 < sigma < 1.0:
                    raise CalibrationError(
                        f"{what}: target share must lie strictly between 0 and 1; got {sigma:.6g}"
                    )
                specs.append(_Spec("output_share", f"output:{k}", region=r, mask=mask, parent=parent,
                                   value=sigma, base=base, target=sigma, index=k, report="output"))
        elif isinstance(tgt, FinalDemandTarget):
            what = f"targets[{k}] (final demand)"
            if tgt.category not in _TARGETABLE_FD:
                raise CalibrationError(
                    f"{what}: unknown category {tgt.category!r}; use one of {_TARGETABLE_FD}"
                )
            c = FD_NAMES.index(tgt.category)
            if tgt.region is None:
                regions = list(range(R))
            elif tgt.region in labels:
                regions = [labels.index(tgt.region)]
            else:
                raise CalibrationError(f"{what}: unknown region {tgt.region!r}; regions are {labels}")
            _resolve_factor(tgt.factor, tgt.ratio, "ratio", what)
            for q in regions:
                if not acc.gdp0[q] > 0:
                    raise CalibrationError(f"{what}: non-positive base value of GDP in region {labels[q]!r}")
                base = float(acc.F0[c][:, q].sum()) / acc.gdp0[q]
                if tgt.factor is not None:
                    if not base > 0:
                        raise CalibrationError(
                            f"{what}: non-positive base value of the ratio in region {labels[q]!r} ({base:.6g})"
                        )
                    rho = float(tgt.factor) * base
                else:
                    rho = float(tgt.ratio)
                if not rho > 0:
                    raise CalibrationError(f"{what}: target share (ratio to GDP) must be positive; got {rho:.6g}")
                covered.add((c, q))
                specs.append(_Spec("final_demand", f"final_demand:{tgt.category}:{labels[q]}", region=q,
                                   category=c, value=rho, base=base, target=rho, index=k, report="final_demand"))
        else:
            raise CalibrationError(
                f"targets[{k}]: unknown target type {type(tgt).__name__}; use VAShareTarget, "
                "OutputTarget or FinalDemandTarget"
            )
    if hold_final_demand_ratios:
        for name in _TARGETABLE_FD:
            c = FD_NAMES.index(name)
            for q in range(R):
                if (c, q) in covered or not acc.gdp0[q] > 0:
                    continue
                base = float(acc.F0[c][:, q].sum()) / acc.gdp0[q]
                if base > 0:
                    specs.append(_Spec("final_demand", f"final_demand:{name}:{labels[q]}", region=q,
                                       category=c, value=base, base=base, target=base, report="final_demand"))
    for r in range(R):
        if acc.cons0[r] > 0 and acc.inc0[r] > 0:
            ratio = acc.cons0[r] / acc.inc0[r]
            specs.append(_Spec("household", f"household:{labels[r]}", region=r, value=ratio,
                               base=ratio, target=ratio))
    return _Resolved(g=g, gdp_targeted=targeted, specs=specs)


def _rows(acc: _Accounts, tech: _Technology, resolved: _Resolved) -> list[_Row]:
    """Turn the specifications into linear rows on gross output and final-demand cells."""
    N, g = acc.N, resolved.g
    rows: list[_Row] = []
    for sp in resolved.specs:
        r = sp.region
        Jr = np.zeros(N, dtype=bool)
        if r >= 0:
            Jr[acc.region_sector_indices[r]] = True
        if sp.kind == "gdp":
            rows.append(_Row(sp.row_kind, tech.v * Jr, [], g[r] * acc.gdp0[r], 1.0))
        elif sp.kind == "va_share":
            rows.append(_Row(sp.row_kind, tech.v * sp.mask - sp.value * tech.v * Jr, [],
                             sp.value * g[r] * acc.gdp0[r], 0.0))
        elif sp.kind == "output":
            rows.append(_Row(sp.row_kind, sp.mask.astype(np.float64), [], sp.target, 1.0))
        elif sp.kind == "output_share":
            rows.append(_Row(sp.row_kind, sp.mask.astype(np.float64) - sp.value * sp.parent,
                             [], sp.value * g[r] * float(acc.x0[sp.parent].sum()), 0.0))
        elif sp.kind == "household":
            rows.append(_Row(sp.row_kind, -sp.value * tech.e * Jr, [(0, r, 1.0)],
                             g[r] * acc.cons0[r], 0.0))
        elif sp.kind == "final_demand":
            rows.append(_Row(sp.row_kind, -sp.value * tech.v * Jr, [(sp.category, r, 1.0)],
                             sp.value * g[r] * acc.gdp0[r], 0.0))
    return rows


# Operators
class _DenseOperator:
    """Constraint matrix held densely: apply = P s, adjoint = P' lam, gram = P diag(d) P'."""

    def __init__(self, P: np.ndarray):
        self.P = np.asarray(P, dtype=np.float64)
        self.m, self.n = self.P.shape

    def apply(self, s: np.ndarray) -> np.ndarray:
        return self.P @ s

    def adjoint(self, lam: np.ndarray) -> np.ndarray:
        return self.P.T @ lam

    def gram(self, d: np.ndarray) -> np.ndarray:
        return (self.P * d[np.newaxis, :]) @ self.P.T


class _FlowOperator:
    """Constraint matrix of the flow formulation, held as sums and N x N products."""

    # Levers: Z.ravel(), imports, value added, final demand .ravel(); rows: balance, intensity, targets

    def __init__(self, Zref, impref, varef, Fref, v, Bt, D, norm):
        self.Zref, self.impref, self.varef, self.Fref = Zref, impref, varef, Fref
        self.N = Zref.shape[0]
        self.R = Fref.shape[2]
        self.v = v
        self.Bt = Bt                       # (mt, N): target coefficients on column totals
        self.D = D                         # (mt, 5, R): target coefficients on final-demand cells
        self.mt = Bt.shape[0]
        self.norm = norm                   # (2N + mt,)
        self.M = 2 * self.N + self.mt
        self.n = self.N * self.N + 2 * self.N + self.Fref.size
        self.keep = np.arange(self.M)
        self.m = self.M

    def restrict(self, keep: np.ndarray) -> None:
        self.keep = np.asarray(keep, dtype=np.int64)
        self.m = len(self.keep)

    def _split(self, s: np.ndarray):
        N = self.N
        nz = N * N
        return (s[:nz].reshape(N, N), s[nz:nz + N], s[nz + N:nz + 2 * N],
                s[nz + 2 * N:].reshape(self.Fref.shape))

    def row_max(self) -> np.ndarray:
        """Largest absolute normalised coefficient of each of the M rows."""
        N = self.N
        aZ, aI, aV, aF = np.abs(self.Zref), np.abs(self.impref), np.abs(self.varef), np.abs(self.Fref)
        offd = aZ.copy()
        np.fill_diagonal(offd, 0.0)
        colmax = np.maximum(aZ.max(axis=0), aI) if N else aI
        bal = np.maximum.reduce([offd.max(axis=1), offd.max(axis=0), aI, aV, aF.max(axis=(0, 2))])
        inten = np.maximum(np.abs(self.v) * colmax, np.abs(1.0 - self.v) * aV)
        tgt = np.zeros(self.mt)
        if self.mt:
            colall = np.maximum(colmax, aV)
            tgt = np.maximum((np.abs(self.Bt) * colall[np.newaxis, :]).max(axis=1),
                             (np.abs(self.D) * aF.max(axis=1)[np.newaxis, :, :]).max(axis=(1, 2)))
        return np.concatenate([bal, inten, tgt]) / self.norm

    def apply(self, s: np.ndarray) -> np.ndarray:
        N = self.N
        sZ, sI, sV, sF = self._split(s)
        Z, imp, va, F = self.Zref * sZ, self.impref * sI, self.varef * sV, self.Fref * sF
        cz = Z.sum(axis=0)
        col = cz + imp + va
        out = np.empty(self.M)
        out[:N] = Z.sum(axis=1) + F.sum(axis=(0, 2)) - col
        out[N:2 * N] = (1.0 - self.v) * va - self.v * (cz + imp)
        if self.mt:
            out[2 * N:] = self.Bt @ col + np.einsum("tcq,cq->t", self.D, F.sum(axis=1))
        return (out / self.norm)[self.keep]

    def adjoint(self, lam: np.ndarray) -> np.ndarray:
        N = self.N
        mu = np.zeros(self.M)
        mu[self.keep] = lam
        mu = mu / self.norm
        muB, muV, muT = mu[:N], mu[N:2 * N], mu[2 * N:]
        kappa = -muB - self.v * muV
        fdpart = np.zeros(self.Fref.shape[::2])
        if self.mt:
            kappa = kappa + self.Bt.T @ muT
            fdpart = np.einsum("tcq,t->cq", self.D, muT)
        out = np.empty(self.n)
        nz = N * N
        out[:nz] = (self.Zref * (muB[:, np.newaxis] + kappa[np.newaxis, :])).ravel()
        out[nz:nz + N] = self.impref * kappa
        out[nz + N:nz + 2 * N] = self.varef * (kappa + muV)
        out[nz + 2 * N:] = (self.Fref * (muB[np.newaxis, :, np.newaxis]
                                         + fdpart[:, np.newaxis, :])).ravel()
        return out

    def gram(self, d: np.ndarray) -> np.ndarray:
        N, mt, v = self.N, self.mt, self.v
        dZ, dI, dV, dF = self._split(d)
        Wz, wi, wv, Wf = self.Zref ** 2 * dZ, self.impref ** 2 * dI, self.varef ** 2 * dV, self.Fref ** 2 * dF
        rz, cz = Wz.sum(axis=1), Wz.sum(axis=0)
        c = cz + wi + wv
        G = np.zeros((self.M, self.M))
        B, V, T = slice(0, N), slice(N, 2 * N), slice(2 * N, self.M)
        idx = np.arange(N)
        # Z cells carry e_Bi + k_j, imports k_j, value added k_j + e_Vj; k_j = -e_Bj - v_j e_Vj + Bt[:, j]
        G[idx, idx] += rz + Wf.sum(axis=(0, 2)) + c
        G[B, B] -= Wz + Wz.T
        G[idx, N + idx] += c * v - wv
        G[N + idx, idx] += c * v - wv
        G[B, V] -= Wz * v[np.newaxis, :]
        G[V, B] -= (Wz * v[np.newaxis, :]).T
        G[N + idx, N + idx] += c * v ** 2 - 2.0 * wv * v + wv
        if mt:
            Bt = self.Bt
            XT = Wz @ Bt.T - c[:, np.newaxis] * Bt.T            # (N, mt): balance x target
            XT += np.einsum("ciq,tcq->it", Wf, self.D)
            G[B, T] += XT
            G[T, B] += XT.T
            VT = (wv - c * v)[:, np.newaxis] * Bt.T              # (N, mt): intensity x target
            G[V, T] += VT
            G[T, V] += VT.T
            D2 = self.D.reshape(mt, -1)
            G[T, T] += (Bt * c[np.newaxis, :]) @ Bt.T + (D2 * Wf.sum(axis=1).ravel()[np.newaxis, :]) @ D2.T
        G /= self.norm[:, np.newaxis] * self.norm[np.newaxis, :]
        return G[np.ix_(self.keep, self.keep)]


# Problem builders
def _log_bound(factor: float | None) -> float:
    return _UNBOUNDED if factor is None else float(np.log(factor))


def _build_fixed(acc: _Accounts, tech: _Technology, resolved: _Resolved, max_scale_factor: float | None = 10.0):
    """Build the fixed-coefficient problem: levers are the 5 x N x R final-demand cells."""
    N, R = acc.N, acc.R
    rows = _rows(acc, tech, resolved)
    m = len(rows)
    fref = resolved.g[acc.region_map][np.newaxis, :, np.newaxis] * acc.F0
    w = np.abs(fref).ravel()
    L = np.full(w.size, _log_bound(max_scale_factor))
    if m == 0:
        return _DenseOperator(np.zeros((0, w.size))), np.zeros(0), w, L, []
    Bx = np.array([row.b for row in rows])
    try:
        Cx = np.linalg.solve((np.eye(N) - tech.A).T, Bx.T).T
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("I - A is singular: the table has no Leontief inverse") from exc
    if not np.all(np.isfinite(Cx)):
        raise CalibrationError("I - A is singular: the table has no Leontief inverse")
    coef = np.repeat(np.repeat(Cx[:, np.newaxis, :, np.newaxis], 5, axis=1), R, axis=3)
    for i, row in enumerate(rows):
        for c, q, val in row.fd:
            coef[i, c, :, q] += val
    norm = np.array([row.norm for row in rows])
    h = np.array([row.h for row in rows])
    P = (coef * fref[np.newaxis]).reshape(m, -1) / norm[:, np.newaxis]
    keep = _keep_rows(np.max(np.abs(P), axis=1), h, [row.kind for row in rows])
    return _DenseOperator(P[keep]), h[keep], w, L, [rows[i].kind for i in keep]


def _build_flows(
    acc: _Accounts, tech: _Technology, resolved: _Resolved,
    max_scale_factor: float | None = 10.0, max_technology_factor: float | None = 3.0,
):
    """Build the flow problem: levers are intermediate, import, value-added and demand cells."""
    N, R = acc.N, acc.R
    rows = _rows(acc, tech, resolved)
    mt = len(rows)
    gj = resolved.g[acc.region_map]
    xref = acc.x0 * gj
    Zref = tech.A * xref[np.newaxis, :]
    impref = tech.imp_share * xref
    varef = tech.v * xref
    Fref = gj[np.newaxis, :, np.newaxis] * acc.F0
    Bt = np.array([row.b for row in rows]).reshape(mt, N)
    D = np.zeros((mt, 5, R))
    for i, row in enumerate(rows):
        for c, q, val in row.fd:
            D[i, c, q] += val
    xnorm = np.where(xref > 0, xref, 1.0)
    norm = np.concatenate([xnorm, xnorm, np.array([row.norm for row in rows])])
    h = np.concatenate([np.zeros(2 * N), np.array([row.h for row in rows])])
    kinds = ([f"balance:{lbl}" for lbl in acc.sector_labels]
             + [f"intensity:{lbl}" for lbl in acc.sector_labels]
             + [row.kind for row in rows])
    op = _FlowOperator(Zref, impref, varef, Fref, tech.v, Bt, D, norm)
    keep = _keep_rows(op.row_max(), h, kinds)
    op.restrict(keep)
    w = np.concatenate([np.abs(Zref).ravel(), np.abs(impref), np.abs(varef), np.abs(Fref).ravel()])
    Lt, Lf = _log_bound(max_technology_factor), _log_bound(max_scale_factor)
    L = np.concatenate([np.full(N * N + N, Lt), np.full(N, _UNBOUNDED), np.full(Fref.size, Lf)])
    return op, h[keep], w, L, [kinds[i] for i in keep]


def _implied_household(op, w: np.ndarray, kinds: list[str]) -> list[int]:
    """Positions of household rows that are combinations of the balance and intensity rows."""
    cand = [i for i, kind in enumerate(kinds) if kind.startswith("household:")]
    ident = [i for i, kind in enumerate(kinds) if kind.startswith(("balance:", "intensity:"))]
    if not cand or not ident:
        return []
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        G = op.gram(np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0))
    Gi, Gc = G[np.ix_(ident, ident)], G[np.ix_(ident, cand)]
    ridge = 1e-14 * max(float(np.trace(Gi)) / len(ident), 1e-300)
    try:
        C = np.linalg.solve(Gi + ridge * np.eye(len(ident)), Gc)
    except np.linalg.LinAlgError:
        return []
    schur = G[cand, cand] - np.einsum("ic,ic->c", Gc, C)
    return [i for i, val in zip(cand, schur) if val <= _IMPLIED * G[i, i]]


def _keep_rows(row_max: np.ndarray, h: np.ndarray, kinds: list[str]) -> np.ndarray:
    """Indices of rows that constrain something; a vacuous row with a target is an error."""
    vac = row_max <= _VACUOUS
    for i in np.where(vac & (h != 0))[0]:
        raise CalibrationError(
            f"targets not reachable: the condition {kinds[int(i)]!r} involves no non-zero flow"
        )
    return np.where(~vac)[0]


# Solver
def _solve_scales(op, h: np.ndarray, w: np.ndarray, L: np.ndarray,
                  tol: float = 1e-10, max_iter: int = 100, hint: str = ""):
    """Minimise the weighted relative entropy of the scales subject to op.apply(s) = h, bounds L."""
    w = np.asarray(w, dtype=np.float64)
    L = np.broadcast_to(np.asarray(L, dtype=np.float64), w.shape)
    h = np.asarray(h, dtype=np.float64)
    m = len(h)
    act = w > 0
    if m == 0:
        return np.ones(w.size), 0, 0.0
    wsafe = np.where(act, w, 1.0)
    bounded = bool(np.any(L[act] < _UNBOUNDED)) if act.any() else False

    def fail(detail: str) -> CalibrationError:
        head = ("no table within the bounds reaches the targets" if bounded
                else "targets not reachable")
        return CalibrationError(f"{head} ({detail}){hint}")

    def expo(lam: np.ndarray) -> np.ndarray:
        return np.where(act, op.adjoint(lam) / wsafe, 0.0)

    def sfun(lam: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(expo(lam), -L, L))

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        lam = np.zeros(m)
        s = sfun(lam)
        r = op.apply(s) - h
        it = 0
        if np.max(np.abs(r)) > tol:
            sv = np.linalg.svd(op.gram(np.where(act, 1.0 / wsafe, 0.0)), compute_uv=False)
            if not np.all(np.isfinite(sv)) or sv[-1] <= sv[0] / _RANK_COND:
                raise CalibrationError(
                    "the conditions are linearly dependent (redundant or contradictory targets, "
                    f"or a degenerate table); condition number {sv[0] / max(sv[-1], 1e-300):.1e}"
                )
        while np.max(np.abs(r)) > tol:
            res = float(np.max(np.abs(r)))
            if it >= max_iter:
                raise fail(f"no convergence after {it} iterations, residual {res:.2e}")
            free = act & (np.abs(expo(lam)) < L)
            H = op.gram(np.where(free, s / wsafe, 0.0))
            mu = 1e-12 * max(float(np.trace(H)) / m, 1e-300)
            d = None
            for _ in range(8):
                try:
                    cand = np.linalg.solve(H + mu * np.eye(m), -r)
                    if np.all(np.isfinite(cand)):
                        d = cand
                        break
                except np.linalg.LinAlgError:
                    pass
                mu *= 1e3
            if d is None:
                raise fail(f"singular system at iteration {it}, residual {res:.2e}")
            n0 = float(np.linalg.norm(r))
            step = 1.0
            while True:
                lam_new = lam + step * d
                s_new = sfun(lam_new)
                r_new = op.apply(s_new) - h
                nn = float(np.linalg.norm(r_new))
                if np.isfinite(nn) and nn <= (1.0 - 1e-4 * step) * n0:
                    break
                step *= 0.5
                if step < 1e-10:
                    raise fail(f"line search failed at iteration {it}, residual {res:.2e}")
            lam, s, r = lam_new, s_new, r_new
            it += 1
        if np.any(act & (L >= _UNBOUNDED) & (np.abs(expo(lam)) >= _UNBOUNDED)):
            raise fail("an unbounded scale ran to its numerical limit")
    return s, it, float(np.max(np.abs(r)))


# Rebuild
def _copy_base(acc: _Accounts) -> dict:
    out = {key: copy.deepcopy(val) for key, val in acc.data.items()}
    # Region keys that came from the config are written, so a saved table reloads with its regions
    if acc.R > 1:
        if "region_map" not in out and acc.cfg.region_map is not None:
            out["region_map"] = acc.region_map.astype(np.int32)
        if "region_labels" not in out and acc.cfg.region_labels is not None:
            out["region_labels"] = list(acc.region_labels)
    return out


def _write_table(acc: _Accounts, out: dict, F: np.ndarray, Z: np.ndarray, imp: np.ndarray,
                 l: np.ndarray, cap: np.ndarray, tax: np.ndarray, prof: np.ndarray) -> None:
    for c, key in enumerate(FD_KEYS):
        shape = np.asarray(acc.data[key]).shape
        out[key] = np.array(F[c], dtype=np.float64).reshape(shape)
    out["Z0"] = np.array(Z, dtype=np.float64)
    out["imp0"], out["l0"], out["cap0"] = np.array(imp), np.array(l), np.array(cap)
    out["tax0"], out["profits0"] = np.array(tax), np.array(prof)
    if "x0" in acc.data:  # an optional x0 is rewritten to the new gross output, never left stale
        out["x0"] = out["Z0"].sum(axis=1) + np.asarray(F, dtype=np.float64).sum(axis=(0, 2))
    if "l0_by_skill" in acc.data:
        base = np.asarray(acc.data["l0_by_skill"], dtype=np.float64)
        out["l0_by_skill"] = base * _safe_div(out["l0"], acc.l0)[np.newaxis, :]


def _rebuild_fixed(acc: _Accounts, tech: _Technology, resolved: _Resolved, s: np.ndarray):
    """Return the new data dict and gross output for final-demand scales s, fixed coefficients."""
    N, R = acc.N, acc.R
    fref = resolved.g[acc.region_map][np.newaxis, :, np.newaxis] * acc.F0
    F = fref * np.asarray(s, dtype=np.float64).reshape(5, N, R)
    try:
        x = np.linalg.solve(np.eye(N) - tech.A, F.sum(axis=(0, 2)))
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("I - A is singular: the table has no Leontief inverse") from exc
    out = _copy_base(acc)
    _write_table(acc, out, F, tech.A * x[np.newaxis, :], tech.imp_share * x,
                 tech.l * x, tech.cap * x, tech.tax * x, tech.prof * x)
    return out, x


def _rebuild_flows(acc: _Accounts, tech: _Technology, resolved: _Resolved, s: np.ndarray):
    """Return the new data dict and gross output for the flow scales s (solved technology)."""
    N, R = acc.N, acc.R
    gj = resolved.g[acc.region_map]
    xref = acc.x0 * gj
    s = np.asarray(s, dtype=np.float64)
    nz = N * N
    Z = tech.A * xref[np.newaxis, :] * s[:nz].reshape(N, N)
    imp = tech.imp_share * xref * s[nz:nz + N]
    F = gj[np.newaxis, :, np.newaxis] * acc.F0 * s[nz + 2 * N:].reshape(5, N, R)
    x = Z.sum(axis=1) + F.sum(axis=(0, 2))
    l, cap, tax = tech.l * x, tech.cap * x, tech.tax * x
    prof = x - Z.sum(axis=0) - imp - l - cap - tax        # residual, so the column identity is exact
    out = _copy_base(acc)
    _write_table(acc, out, F, Z, imp, l, cap, tax, prof)
    return out, x


# Verification and measurement
def _measure(model: Any, acc: _Accounts, sp: _Spec) -> float:
    """Measure the quantity a specification targets on a model built from the new table."""
    x = np.asarray(model.x0, dtype=np.float64)
    va = x - np.asarray(model.Z0).sum(axis=0) - np.asarray(model.imp_share) * x
    rsi = model.region_sector_indices
    if sp.kind == "gdp":
        return float(va[rsi[sp.region]].sum())
    if sp.kind == "va_share":
        return float(va[sp.mask].sum() / va[rsi[sp.region]].sum())
    if sp.kind == "output":
        return float(x[sp.mask].sum())
    if sp.kind == "output_share":
        return float(x[sp.mask].sum() / x[sp.parent].sum())
    if sp.kind == "household":
        inc = float((np.asarray(model.l0) + np.asarray(model.profits0))[rsi[sp.region]].sum())
        return float(np.asarray(model.cons_vec_r)[:, sp.region].sum() / inc)
    attr = ("cons_vec_r", "gov_vec_r", "inv_vec_r", "invnt_vec_r", "exp_vec_r")[sp.category]
    return float(np.asarray(getattr(model, attr))[:, sp.region].sum() / va[rsi[sp.region]].sum())


def _verify(new_data: dict, acc: _Accounts, tech: _Technology, resolved: _Resolved,
            identity_tol: float = 1e-9):
    """Check the new table against identities and targets through the loader; return that model."""
    def bad(msg: str) -> CalibrationError:
        return CalibrationError(f"verification failed: {msg}")

    Z = np.asarray(new_data["Z0"], dtype=np.float64)
    F = np.stack([_lift(new_data[key]) for key in FD_KEYS])
    x = Z.sum(axis=1) + F.sum(axis=(0, 2))
    if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(F))):
        raise bad("non-finite flows")
    xmax = float(np.max(np.abs(x))) if x.size else 0.0
    if np.any(x < -1e-12 * xmax):
        j = int(np.argmin(x))
        raise bad(
            f"negative gross output in sector {acc.sector_labels[j]!r} ({x[j]:.6g}): the least-change table "
            "drives it below zero, which happens when a negative final-demand cell (for example destocking) "
            "grows; put an OutputTarget on that sector to hold its output"
        )
    if np.any(np.abs(x[~acc.active]) > 1e-12 * xmax):
        raise bad("a sector with zero base output has output in the new table")
    col = (Z.sum(axis=0) + np.asarray(new_data["imp0"]) + np.asarray(new_data["l0"])
           + np.asarray(new_data["cap0"]) + np.asarray(new_data["tax0"]) + np.asarray(new_data["profits0"]))
    gap = float(np.max(np.abs(x - col))) if x.size else 0.0
    if gap > identity_tol * max(xmax, 1e-300):
        raise bad(f"column identity violated by {gap:.3e} (largest output {xmax:.3e})")
    try:
        model = InputOutputModel(n_periods=2, time_frequency=acc.cfg.time_frequency,
                                 config=acc.cfg.clone(), _data_dict=new_data)
    except Exception as exc:
        raise bad(f"the loader rejects the new table: {exc}") from exc
    for sp in resolved.specs:
        if sp.row_kind in resolved.dropped and sp.row_kind not in resolved.implied:
            continue
        got = _measure(model, acc, sp)
        if not np.isfinite(got) or abs(got / sp.target - 1.0) > _TARGET_RTOL:
            raise bad(f"{sp.row_kind}: target {sp.target:.10g}, achieved {got:.10g}")
    A_new = np.asarray(model.A, dtype=np.float64)
    if np.any(A_new < -1e-12):
        raise bad("negative technical coefficient")
    act = acc.active
    intensity = A_new.sum(axis=0) + np.asarray(model.imp_share)
    want = 1.0 - tech.v
    dev = float(np.max(np.abs(intensity - want)[act])) if act.any() else 0.0
    if dev > _TARGET_RTOL:
        raise bad(f"input intensity per unit of output deviates by {dev:.3e}")
    return model


# Diagnostics
def _quantiles(values: np.ndarray) -> dict:
    if values.size == 0:
        return {key: 1.0 for key in ("min", "p05", "p25", "p50", "p75", "p95", "max")}
    q = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return dict(zip(("min", "p05", "p25", "p50", "p75", "p95", "max"), (float(val) for val in q)))


def _fd_ratios(F: np.ndarray, gdp: np.ndarray) -> dict:
    return {name: _safe_div(F[c].sum(axis=0), gdp) for c, name in enumerate(FD_NAMES)}


def _run_check(data: dict, config: ModelConfig | None, run: bool):
    """Build a model under the caller's config; return (drift or None, A_essential or None)."""
    cfg = config.clone() if config is not None else ModelConfig()
    cfg.n_periods = _DRIFT_PERIODS
    model = InputOutputModel(n_periods=_DRIFT_PERIODS, time_frequency=cfg.time_frequency,
                             config=cfg, _data_dict=copy.deepcopy(data))
    essential = getattr(model, "A_essential", None)
    drift = None
    if run:
        x = np.asarray(model.run_model()["gross_output"], dtype=np.float64)
        act = x[:, 0] > 0
        drift = float(np.max(np.abs(x[act] / x[act][:, [0]] - 1.0))) if act.any() else 0.0
    return drift, essential


def _diagnose(acc, tech, resolved, model_new, mode, s, w, L, it, res, x_new, new_data,
              config, check_stationarity) -> dict:
    N, R, labels = acc.N, acc.R, acc.region_labels
    warns: list[str] = []
    act = w > 0
    lns = np.where(act, np.log(np.where(act, s, 1.0)), 0.0)
    at_bound = act & (L < _UNBOUNDED) & (np.abs(lns) >= L * (1.0 - 1e-9))
    nz = N * N
    if mode == "solved":
        sZ, sI, sF = s[:nz].reshape(N, N), s[nz:nz + N], s[nz + 2 * N:]
        aZ, aF = act[:nz].reshape(N, N), act[nz + 2 * N:]
        logZ = np.where(aZ, np.log(np.where(aZ, sZ, 1.0)), 0.0)
        row_f = np.exp(_safe_div(logZ.sum(axis=1), aZ.sum(axis=1).astype(float)))
        col_f = np.exp(_safe_div(logZ.sum(axis=0), aZ.sum(axis=0).astype(float)))
        tech_q = _quantiles(sZ[aZ])
    else:
        sF, aF = s, act
        row_f = col_f = None
        tech_q = None

    # Most extreme levers, value added excluded
    order = np.argsort(-np.abs(lns))
    extreme = []
    for k in order:
        if len(extreme) == 5 or not act[k] or lns[k] == 0.0:
            break
        k = int(k)
        if mode == "solved" and k < nz:
            entry = {"kind": "intermediate", "sector": acc.sector_labels[k // N],
                     "buyer": acc.sector_labels[k % N]}
        elif mode == "solved" and k < nz + N:
            entry = {"kind": "imports", "sector": acc.sector_labels[k - nz], "buyer": None}
        elif mode == "solved" and k < nz + 2 * N:
            continue
        else:
            c, j, q = np.unravel_index(k - (nz + 2 * N if mode == "solved" else 0), (5, N, R))
            entry = {"kind": FD_NAMES[int(c)], "sector": acc.sector_labels[int(j)], "buyer": labels[int(q)]}
        entry["scale"] = float(s[k])
        extreme.append(entry)

    rsi = model_new.region_sector_indices
    x2 = np.asarray(model_new.x0)
    va2 = x2 - np.asarray(model_new.Z0).sum(axis=0) - np.asarray(model_new.imp_share) * x2
    gdp_new = np.array([va2[J].sum() for J in rsi])
    F_new = np.stack([_lift(new_data[key]) for key in FD_KEYS])
    targets = [{"kind": sp.report, "base": float(sp.base), "target": float(sp.target),
                "achieved": float(_measure(model_new, acc, sp)), "index": sp.index, "row": sp.row_kind}
               for sp in resolved.specs if sp.report]
    kept_household = {sp.region for sp in resolved.specs
                      if sp.kind == "household" and sp.row_kind not in resolved.dropped}
    inc_new = np.array([(np.asarray(model_new.l0) + np.asarray(model_new.profits0))[J].sum() for J in rsi])
    lab_new = np.array([np.asarray(model_new.l0)[J].sum() for J in rsi])
    lab_old = np.array([acc.l0[J].sum() for J in rsi])
    household = {
        "ratio_constrained": np.array([r in kept_household for r in range(R)]),
        "consumption_factor": _safe_div(F_new[0].sum(axis=0), acc.cons0),
        "income_factor": _safe_div(inc_new, acc.inc0),
        "savings_rate_base": np.asarray(acc.model.savings_rate_r, dtype=float).copy(),
        "savings_rate_calibrated": np.asarray(model_new.savings_rate_r, dtype=float).copy(),
        "income_wedge_base": np.asarray(acc.model._baseline_income_wedge_r, dtype=float).copy(),
        "income_wedge_calibrated": np.asarray(model_new._baseline_income_wedge_r, dtype=float).copy(),
    }
    fd_base, fd_new = _fd_ratios(acc.F0, acc.gdp0), _fd_ratios(F_new, gdp_new)

    # Warnings
    g = resolved.g
    if np.any(resolved.gdp_targeted & ((g < 0.5) | (g > 5.0))):
        warns.append("a GDP factor is below 0.5 or above 5; check that it is a factor, not a growth rate")
    v_base = _safe_div(acc.l0 + acc.cap0 + acc.tax0 + acc.profits0, acc.x0)
    lost = acc.active & (v_base > 0) & (tech.v <= 0)
    if lost.any():
        warns.append(f"the given technology leaves {int(lost.sum())} sector(s) with non-positive value added "
                     f"per unit of output (first: {acc.sector_labels[int(np.argmax(lost))]!r}); "
                     "check new_A column sums plus import shares")
    warns.extend(tech.notes)
    if at_bound.any():
        warns.append(f"{int(at_bound.sum())} scale(s) sit at a bound; the targets strain the bounds")
    moved = [f"{name} of {labels[q]}" for name in FD_NAMES[1:] for q in range(R)
             if fd_base[name][q] > 0 and fd_new[name][q] > 0
             and not 0.5 <= fd_new[name][q] / fd_base[name][q] <= 2.0]
    if moved:
        warns.append("final-demand ratios to GDP changed by more than a factor 2: " + ", ".join(moved)
                     + "; consider FinalDemandTarget or hold_final_demand_ratios")
    _m = acc.model
    _funds = (1.0 - _m.c_other_coef_r) * (1.0 - _m._bench_tax_rate_r) * _m._base_production_income_r
    if np.any(_funds < _m.base_consumption_total_r * (1.0 - 1e-12)):
        warns.append("a region's base household income is below its consumption (income wedge > 0)")
    if getattr(acc.cfg, "savings_rate_by_skill", None) is not None and "l0_by_skill" in acc.data:
        warns.append("savings_rate_by_skill is set: savings rates follow the skill mix and may change")
    if resolved.dropped:
        warns.append("conditions that hold identically were dropped: " + ", ".join(resolved.dropped))
    rewritten = set(FD_KEYS) | {"Z0", "x0", "l0", "cap0", "tax0", "imp0", "profits0", "l0_by_skill",
                                "sector_labels", "sector_names", "region_map", "region_labels"}
    unscaled = [key for key in acc.data if key not in rewritten]
    stale = []
    if "consumer_taxes_total" in acc.data and np.any(np.asarray(acc.data["consumer_taxes_total"]) != 0):
        stale.append("consumer_taxes_total")
    fdi = acc.data.get("fd_imports_totals")
    if isinstance(fdi, Mapping) and any(_is_real(val) and val != 0 for val in fdi.values()):
        stale.append("fd_imports_totals")
    if stale:
        warns.append("copied unchanged and therefore stale: " + ", ".join(stale))

    drift_base = drift_new = None
    essential_changes = None
    caller_pf = (config.prod_function if config is not None else ModelConfig().prod_function)
    if check_stationarity or caller_pf == "leontief.adapted":
        try:
            drift_base, ess_base = _run_check(acc.data, config, check_stationarity)
            drift_new, ess_new = _run_check(new_data, config, check_stationarity)
            if caller_pf == "leontief.adapted" and ess_base is not None and ess_new is not None:
                essential_changes = int(np.sum(np.asarray(ess_base) != np.asarray(ess_new)))
        except Exception as exc:
            drift_base = drift_new = None
            warns.append(f"the stationarity check could not be run under the given config: {exc}")
    if drift_new is not None and drift_new > _DRIFT_WARN:
        also = "the base table drifts too" if (drift_base or 0.0) > _DRIFT_WARN else "the base table does not"
        warns.append(f"an unshocked run on the calibrated table drifts by {drift_new:.2e} under this "
                     f"config ({also})")
    if essential_changes:
        warns.append(f"{essential_changes} essential-input cell(s) are classified differently on the new "
                     "table; pass the base classification to model.set_essential_inputs(...) to keep it")
    for msg in warns:
        logger.warning("calibrate_static: %s", msg)

    return {
        "mode": mode,
        "iterations": int(it),
        "max_residual": float(res),
        "n_active_levers": int(act.sum()),
        "n_scales_at_bound": int(at_bound.sum()),
        "scale_quantiles": _quantiles(sF[aF]),
        "technology_scale_quantiles": tech_q,
        "extreme_levers": extreme,
        "row_factors": row_f,
        "column_factors": col_f,
        "gdp_target": np.where(resolved.gdp_targeted, g * acc.gdp0, np.nan),
        "targets": targets,
        "household": household,
        "final_demand_to_gdp_base": fd_base,
        "final_demand_to_gdp_calibrated": fd_new,
        "labour_factor": _safe_div(lab_new, lab_old),
        "baseline_drift_base": drift_base,
        "baseline_drift_calibrated": drift_new,
        "essential_input_changes": essential_changes,
        "dropped_rows": list(resolved.dropped),
        "unscaled_keys": unscaled,
        "warnings": warns,
    }


# Public functions
def calibrate_static(
    data: dict | str | os.PathLike,
    gdp_factor: float | Mapping[str, float | None],
    targets: Sequence[VAShareTarget | OutputTarget | FinalDemandTarget] = (),
    *,
    new_A: np.ndarray | None = None,
    solve_technology: bool = False,
    labour_productivity: Any = None,
    capital_productivity: Any = None,
    value_added_closure: str = "proportional",
    hold_final_demand_ratios: bool = False,
    config: ModelConfig | None = None,
    max_scale_factor: float | None = 10.0,
    max_technology_factor: float | None = 3.0,
    tol: float = 1e-10,
    max_iter: int = 100,
    check_stationarity: bool = True,
) -> StaticCalibrationResult:
    """Re-base an IO data dict to the targets as the least change from uniform growth."""
    for name, val in (("max_scale_factor", max_scale_factor), ("max_technology_factor", max_technology_factor)):
        if val is not None and (not _is_real(val) or not np.isfinite(val) or val <= 1.0):
            raise CalibrationError(f"invalid option: {name} must be None or a number above 1; got {val!r}")
    if not _is_real(tol) or not 0.0 < tol <= 1e-9:
        raise CalibrationError(f"invalid option: tol must lie in (0, 1e-9]; got {tol!r}")
    if not isinstance(max_iter, numbers.Integral) or isinstance(max_iter, bool) or max_iter < 1:
        raise CalibrationError(f"invalid option: max_iter must be a positive integer; got {max_iter!r}")

    acc = _read_accounts(data, config)
    tech = _prepare_technology(acc, new_A, labour_productivity, capital_productivity, value_added_closure)
    _check_leontief(acc, tech)
    resolved = _resolve_targets(acc, gdp_factor, targets, hold_final_demand_ratios)
    mode = "solved" if solve_technology else "fixed"
    if mode == "fixed":
        op, h, w, L, kinds = _build_fixed(acc, tech, resolved, max_scale_factor)
        hint = (f"; bound on final-demand scales: {max_scale_factor}; technology is fixed: "
                "consider solve_technology=True or a new_A")
    else:
        op, h, w, L, kinds = _build_flows(acc, tech, resolved, max_scale_factor, max_technology_factor)
        hint = (f"; bounds: {max_scale_factor} on final-demand scales, "
                f"{max_technology_factor} on technology scales")
        implied = _implied_household(op, w, kinds)
        if implied:
            stay = np.array([i not in implied for i in range(len(kinds))])
            resolved.implied = [kinds[i] for i in implied]
            op.restrict(op.keep[stay])
            h, kinds = h[stay], [kind for kind, flag in zip(kinds, stay) if flag]
    resolved.dropped = [sp.row_kind for sp in resolved.specs if sp.row_kind not in kinds]
    s, it, res = _solve_scales(op, h, w, L, tol=tol, max_iter=int(max_iter), hint=hint)
    if mode == "fixed":
        new_data, x_new = _rebuild_fixed(acc, tech, resolved, s)
        tech_scales = None
        fd_scales = s.reshape(5, acc.N, acc.R)
    else:
        new_data, x_new = _rebuild_flows(acc, tech, resolved, s)
        nz = acc.N * acc.N
        tech_scales = s[:nz].reshape(acc.N, acc.N).copy()
        fd_scales = s[nz + 2 * acc.N:].reshape(5, acc.N, acc.R)
    model_new = _verify(new_data, acc, tech, resolved, identity_tol=max(1e-9, 20.0 * tol))
    diagnostics = _diagnose(acc, tech, resolved, model_new, mode, s, w, L, it, res, x_new, new_data,
                            config, check_stationarity)
    x2 = np.asarray(model_new.x0, dtype=np.float64)
    va2 = x2 - np.asarray(model_new.Z0).sum(axis=0) - np.asarray(model_new.imp_share) * x2
    logger.info(
        "calibrate_static: mode=%s, %d iteration(s), residual %.2e, final-demand scales in [%.3f, %.3f]",
        mode, it, res, diagnostics["scale_quantiles"]["min"], diagnostics["scale_quantiles"]["max"],
    )
    return StaticCalibrationResult(
        data=new_data,
        A=np.asarray(model_new.A, dtype=np.float64).copy(),
        scales=resolved.g[acc.region_map][np.newaxis, :, np.newaxis] * fd_scales,
        technology_scales=tech_scales,
        output_factor=_safe_div(x2, acc.x0),
        gdp_base=acc.gdp0.copy(),
        gdp_calibrated=np.array([va2[J].sum() for J in model_new.region_sector_indices]),
        diagnostics=diagnostics,
    )


def calibrate_path(
    data: dict | str | os.PathLike,
    steps: Sequence[Mapping[str, Any]],
    **common: Any,
) -> list[StaticCalibrationResult]:
    """Chain calibrations; each step holds calibrate_static arguments on the previous table."""
    if isinstance(steps, (str, bytes, Mapping)) or not isinstance(steps, Sequence):
        raise CalibrationError("invalid option: steps must be a sequence of mappings")
    results: list[StaticCalibrationResult] = []
    current: Any = data
    for k, step in enumerate(steps):
        if not isinstance(step, Mapping):
            raise CalibrationError(f"step {k}: each step must be a mapping of calibrate_static arguments")
        kwargs = {**common, **step}
        if "gdp_factor" not in kwargs:
            raise CalibrationError(f"step {k}: gdp_factor is missing")
        try:
            result = calibrate_static(current, **kwargs)
        except CalibrationError as exc:
            raise CalibrationError(f"step {k}: {exc}") from exc
        except TypeError as exc:
            raise CalibrationError(f"step {k}: invalid option: {exc}") from exc
        results.append(result)
        current = result.data
    return results
