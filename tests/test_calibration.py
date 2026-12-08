"""Tests for the optional static baseline calibration module."""

from __future__ import annotations

import copy
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

from pyMacroIO.model import InputOutputModel
from pyMacroIO.config import ModelConfig
from pyMacroIO.calibration import (
    calibrate_static,
    calibrate_path,
    VAShareTarget,
    OutputTarget,
    FinalDemandTarget,
    StaticCalibrationResult,
    CalibrationError,
)
from pyMacroIO.calibration import (
    _read_accounts,
    _prepare_technology,
    _resolve_targets,
    _build_fixed,
    _build_flows,
    _solve_scales,
    _rebuild_fixed,
    _rebuild_flows,
    _verify,
    _DenseOperator,
    _FlowOperator,
)

from conftest import (
    _make_data_dict,
    _make_inactive_sector_data_dict,
    _make_klems_data_dict,
    _make_two_region_data_dict,
    _make_bilateral_data_dict,
    _make_skill_data_dict,
    _make_row_data_dict,
    _make_wide_data_dict,
)


# Constants
FD_KEYS = ("cons_vec", "gov_vec", "inv_vec", "invnt_vec", "exp_vec")
CATEGORIES = ("consumption", "government", "investment", "inventories", "exports")
FLOW_KEYS = ("Z0", "l0", "cap0", "tax0", "imp0", "profits0") + FD_KEYS
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXAMPLE_1R = DATA_DIR / "example_data.pkl"
EXAMPLE_2R = DATA_DIR / "example_data_2region.pkl"

FIXTURE_FACTORIES = {
    "minimal":         _make_data_dict,
    "inactive_sector": _make_inactive_sector_data_dict,
    "klems":           _make_klems_data_dict,
    "two_region":      _make_two_region_data_dict,
    "bilateral":       _make_bilateral_data_dict,
    "skill":           _make_skill_data_dict,
    "row":             _make_row_data_dict,
    "wide":            _make_wide_data_dict,
}
MODES = [False, True]   # solve_technology

# Cases on the wide fixture
CASE_B = {"R0": 1.2, "R1": 1.4}


def _case_c_targets() -> list:
    """Return the two VA-share targets of case C."""
    return [VAShareTarget([0, 1], factor=1.05), VAShareTarget([8, 9], factor=0.95)]


# Helpers
def _model(data: dict, n_periods: int = 2, **cfg) -> InputOutputModel:
    """Return a quarterly model (Leontief unless overridden) on a deep copy of data."""
    cfg.setdefault("prod_function", "leontief")
    config = ModelConfig(n_periods=n_periods, time_frequency="quarterly", **cfg)
    return InputOutputModel(
        n_periods=n_periods,
        time_frequency="quarterly",
        config=config,
        _data_dict=copy.deepcopy(data),
    )


def _va(m: InputOutputModel) -> np.ndarray:
    """Return value added by sector as the model defines GDP."""
    return m.x0 - m.Z0.sum(axis=0) - m.imp_share * m.x0


def _gdp(m: InputOutputModel) -> np.ndarray:
    """Return base-year GDP by region."""
    va = _va(m)
    return np.array([va[J].sum() for J in m.region_sector_indices])


def _va_share(m: InputOutputModel, sectors) -> float:
    """Return the value-added share of a sector group in its region."""
    sectors = list(sectors)
    r = int(m.region_map[sectors[0]])
    return float(_va(m)[sectors].sum() / _gdp(m)[r])


def _fd_stack(m: InputOutputModel) -> np.ndarray:
    """Return the (5, N, R) final-demand stack in category order."""
    return np.stack([m.cons_vec_r, m.gov_vec_r, m.inv_vec_r, m.invnt_vec_r, m.exp_vec_r])


def _fd_ratio(m: InputOutputModel, category: str, r: int) -> float:
    """Return final demand of a category bought by region r over that region's GDP."""
    return float(_fd_stack(m)[CATEGORIES.index(category), :, r].sum() / _gdp(m)[r])


def _household_ratio(m: InputOutputModel) -> np.ndarray:
    """Return household consumption over production income (l0 + profits0) by region."""
    inc = np.array([(m.l0 + m.profits0)[J].sum() for J in m.region_sector_indices])
    return m.base_consumption_total_r / inc


def _g_vector(gdp_factor, labels) -> np.ndarray:
    """Return reference growth factors by region (1.0 for a free region)."""
    if isinstance(gdp_factor, dict):
        return np.array([1.0 if gdp_factor[lbl] is None else gdp_factor[lbl] for lbl in labels])
    return np.full(len(labels), float(gdp_factor))


def _solved_fd_scales(result: StaticCalibrationResult, base: InputOutputModel, gdp_factor) -> np.ndarray:
    """Return final-demand scales relative to uniform growth on cells with non-zero base value."""
    g = _g_vector(gdp_factor, base.region_labels)
    rel = result.scales / g[base.region_map][None, :, None]
    return rel[_fd_stack(base) != 0]


def _technology_on_flows(result: StaticCalibrationResult, base: InputOutputModel) -> np.ndarray:
    """Return technology scales on intermediate cells with non-zero base flow."""
    return np.asarray(result.technology_scales)[base.Z0 != 0]


def _assert_range(values: np.ndarray, lo: float, hi: float, atol: float = 2e-3) -> None:
    """Assert that min and max of values match an expected range."""
    np.testing.assert_allclose(np.min(values), lo, atol=atol)
    np.testing.assert_allclose(np.max(values), hi, atol=atol)


def _assert_gdp(new: InputOutputModel, base: InputOutputModel, gdp_factor) -> None:
    """Assert that every targeted region's GDP equals factor x base GDP."""
    g_new, g_base = _gdp(new), _gdp(base)
    for r, lbl in enumerate(base.region_labels):
        f = gdp_factor[lbl] if isinstance(gdp_factor, dict) else gdp_factor
        if f is not None:
            np.testing.assert_allclose(g_new[r], f * g_base[r], rtol=1e-8)


def _assert_household(new: InputOutputModel, base: InputOutputModel) -> None:
    """Assert that the household consumption-to-income ratio is held in every region."""
    np.testing.assert_allclose(_household_ratio(new), _household_ratio(base), rtol=1e-8)


def _assert_identities(data: dict) -> None:
    """Assert row and column IO identities of a data dict to 1e-9 x max output."""
    Z = np.asarray(data["Z0"])
    N = Z.shape[0]
    f = sum(np.asarray(data[k]).reshape(N, -1).sum(axis=1) for k in FD_KEYS)
    x = Z.sum(axis=1) + f
    col = (Z.sum(axis=0) + np.asarray(data["imp0"]) + np.asarray(data["l0"])
           + np.asarray(data["cap0"]) + np.asarray(data["tax0"]) + np.asarray(data["profits0"]))
    assert np.max(np.abs(x - col)) <= 1e-9 * np.max(np.abs(x))


def _drift(data: dict, n_periods: int = 20, **cfg) -> float:
    """Return the largest relative move of GDP or any active sector's output in an unshocked run."""
    res = _model(data, n_periods=n_periods, **cfg).run_model(validate=True)
    x = res["gross_output"]
    active = x[:, 0] > 0
    gdp_move = np.max(np.abs(res["gdp"] / res["gdp"][0] - 1.0))
    x_move = np.max(np.abs(x[active] / x[active, :1] - 1.0))
    return float(max(gdp_move, x_move))


def _assert_data_equal(a: dict, b: dict, rtol: float = 0.0) -> None:
    """Assert that two data dicts have the same keys and equal values."""
    assert set(a) == set(b)
    for key in a:
        va, vb = a[key], b[key]
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            assert np.shape(va) == np.shape(vb), key
            np.testing.assert_allclose(va, vb, rtol=rtol, atol=0.0, err_msg=key)
        else:
            assert va == vb, key


def _assert_flows_close(a: dict, b: dict, rtol: float = 1e-8) -> None:
    """Assert that the flow arrays of two calibrated tables agree."""
    for key in FLOW_KEYS:
        scale = np.max(np.abs(np.asarray(a[key]))) + 1e-300
        np.testing.assert_allclose(b[key], a[key], rtol=rtol, atol=rtol * scale, err_msg=key)


def _all_arrays(obj):
    """Yield every ndarray inside a (possibly nested) dict or list."""
    if isinstance(obj, np.ndarray):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _all_arrays(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _all_arrays(v)


def _dense(op) -> np.ndarray:
    """Assemble the dense matrix of an operator from apply on unit vectors."""
    return np.column_stack([op.apply(e) for e in np.eye(op.n)])


def _closed_economy() -> dict:
    """Return a closed two-sector single-region dictionary with household consumption only."""
    zeros = np.zeros((2, 1), dtype=np.float64)
    return {
        "sector_labels":        ["a", "b"],
        "Z0":                   np.array([[0., 10.], [5., 0.]], dtype=np.float64),
        "l0":                   np.array([20., 12.], dtype=np.float64),
        "cap0":                 np.zeros(2, dtype=np.float64),
        "tax0":                 np.zeros(2, dtype=np.float64),
        "imp0":                 np.zeros(2, dtype=np.float64),
        "profits0":             np.array([15., 8.], dtype=np.float64),
        "cons_vec":             np.array([[30.], [25.]], dtype=np.float64),
        "gov_vec":              zeros.copy(),
        "inv_vec":              zeros.copy(),
        "invnt_vec":            zeros.copy(),
        "exp_vec":              zeros.copy(),
        "consumer_taxes_total": 0.0,
        "fd_imports_totals":    {"cons": 0.0, "gov": 0.0, "inv": 0.0, "invnt": 0.0, "exp": 0.0},
    }


def _singular_economy() -> dict:
    """Return a two-sector dictionary with Z0 = [[0, 5], [5, 0]] and zero value added."""
    d = _closed_economy()
    d["Z0"] = np.array([[0., 5.], [5., 0.]], dtype=np.float64)
    for key in ("l0", "cap0", "tax0", "imp0", "profits0"):
        d[key] = np.zeros(2, dtype=np.float64)
    for key in FD_KEYS:
        d[key] = np.zeros((2, 1), dtype=np.float64)
    return d


def _zero_gdp_region() -> dict:
    """Return the two-region fixture with region 1 (sector C) carrying zero value added."""
    d = _make_two_region_data_dict()
    d["imp0"][2] = 20.0
    for key in ("l0", "cap0", "tax0", "profits0"):
        d[key][2] = 0.0
    return d


def _no_region_keys(d: dict) -> dict:
    """Return a copy of d without region_map and region_labels."""
    d = copy.deepcopy(d)
    d.pop("region_map", None)
    d.pop("region_labels", None)
    return d


def _wide_region_config(**kw) -> ModelConfig:
    """Return a config carrying the wide fixture's regions."""
    return ModelConfig(
        n_regions=2,
        region_map=np.array([0] * 6 + [1] * 6, dtype=np.int32),
        region_labels=["R0", "R1"],
        **kw,
    )


def _white_box_fixed(data: dict, gdp_factor, targets=(), bound: float | None = 10.0):
    """Return (acc, tech, resolved, op, h, w, L, row_kinds) for fixed mode."""
    acc = _read_accounts(data, config=None)
    tech = _prepare_technology(acc)
    resolved = _resolve_targets(acc, gdp_factor, targets)
    op, h, w, L, kinds = _build_fixed(acc, tech, resolved, max_scale_factor=bound)
    return acc, tech, resolved, op, h, w, L, kinds


def _white_box_flows(data: dict, gdp_factor, targets=()):
    """Return (acc, tech, resolved, op, h, w, L, row_kinds) for solved-technology mode."""
    acc = _read_accounts(data, config=None)
    tech = _prepare_technology(acc)
    resolved = _resolve_targets(acc, gdp_factor, targets)
    op, h, w, L, kinds = _build_flows(acc, tech, resolved, max_scale_factor=10.0, max_technology_factor=3.0)
    return acc, tech, resolved, op, h, w, L, kinds


def _box_residual(P: np.ndarray, h: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                  iterations: int = 5000) -> float:
    """Return min ||P s - h|| over the box lo <= s <= hi by accelerated projected gradient."""
    step = 1.0 / np.linalg.norm(P, 2) ** 2
    s = y = np.clip(np.ones(P.shape[1]), lo, hi)
    t = 1.0
    for _ in range(iterations):
        s_new = np.clip(y - step * (P.T @ (P @ y - h)), lo, hi)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = s_new + (t - 1.0) / t_new * (s_new - s)
        s, t = s_new, t_new
    return float(np.linalg.norm(P @ s - h))


# Module fixtures
@pytest.fixture(scope="module")
def case_c_fixed(wide_data):
    """Return the fixed-mode result of case C on the wide fixture."""
    return calibrate_static(wide_data, CASE_B, _case_c_targets())


@pytest.fixture(scope="module")
def case_c_solved(wide_data):
    """Return the solved-technology result of case C on the wide fixture."""
    return calibrate_static(wide_data, CASE_B, _case_c_targets(), solve_technology=True)


@pytest.fixture(scope="module")
def wide_base(wide_data):
    """Return a Leontief model on the base wide fixture."""
    return _model(wide_data)


# Identity and uniform growth
def _check_uniform(name: str, g: float, solve_technology: bool) -> None:
    """Calibrate a fixture to uniform growth g and check the result is the exact scaled table."""
    data = FIXTURE_FACTORIES[name]()
    before = copy.deepcopy(data)
    result = calibrate_static(data, g, solve_technology=solve_technology)
    base = _model(before)

    _assert_data_equal(data, before)
    assert result.diagnostics["iterations"] == 0
    assert result.diagnostics["mode"] == ("solved" if solve_technology else "fixed")
    assert set(result.data) == set(before) | {"profits0"}

    for key, old in before.items():
        new = result.data[key]
        if key in FLOW_KEYS or key == "l0_by_skill":
            assert np.shape(new) == np.shape(old), key
            np.testing.assert_allclose(new, g * np.asarray(old), rtol=1e-10, atol=1e-12, err_msg=key)
        elif key == "region_map":
            np.testing.assert_array_equal(new, old)
        elif isinstance(old, np.ndarray):
            np.testing.assert_allclose(new, old)
        else:
            assert new == old, key

    for new in _all_arrays(result.data):
        for old in _all_arrays(data):
            assert not np.shares_memory(new, old)

    np.testing.assert_allclose(result.A, base.A, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(result.scales, g, rtol=1e-12)
    assert result.scales.shape == (5, base.N, base.n_regions)
    active = base.x0 > 0
    np.testing.assert_allclose(result.output_factor[active], g, rtol=1e-10)
    np.testing.assert_allclose(result.gdp_base, _gdp(base), rtol=1e-10)
    np.testing.assert_allclose(result.gdp_calibrated, g * _gdp(base), rtol=1e-10)
    if solve_technology:
        np.testing.assert_allclose(_technology_on_flows(result, base), 1.0, rtol=1e-10)
    else:
        assert result.technology_scales is None


class TestIdentity:
    """g = 1 returns the input table unchanged on every fixture in both modes."""

    @pytest.mark.parametrize("solve_technology", MODES)
    @pytest.mark.parametrize("name", sorted(FIXTURE_FACTORIES))
    def test_unit_factor_reproduces_input(self, name: str, solve_technology: bool) -> None:
        """Zero iterations, arrays equal the input, input untouched, no shared memory, same A."""
        _check_uniform(name, 1.0, solve_technology)


class TestHomothetic:
    """A uniform factor scales every flow exactly on every fixture in both modes."""

    @pytest.mark.parametrize("solve_technology", MODES)
    @pytest.mark.parametrize("name", sorted(FIXTURE_FACTORIES))
    def test_uniform_factor_scales_table(self, name: str, solve_technology: bool) -> None:
        """g = 1.7: zero iterations and every flow array equals 1.7 x the input."""
        _check_uniform(name, 1.7, solve_technology)


# Targets
WIDE_FIXED_CASES = {
    "B": (CASE_B, [], (0.925, 1.049)),
    "C": (CASE_B, [([0, 1], 1.05), ([8, 9], 0.95)], (0.868, 1.095)),
    "D": (1.3, [([4], 1.10)], (0.543, 1.439)),
    "E": (1.3, [([0, 1], 1.08), ([2], 0.94)], (0.889, 1.149)),
}


class TestTargetsHit:
    """Fixed-mode VA-share and GDP targets are met exactly in a freshly loaded model."""

    @pytest.mark.parametrize("case", sorted(WIDE_FIXED_CASES))
    def test_wide_cases(self, case: str, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Cases B-E: GDP and every share target recomputed from the new table to 1e-8."""
        g, spec, s_range = WIDE_FIXED_CASES[case]
        targets = [VAShareTarget(G, factor=f) for G, f in spec]
        result = calibrate_static(wide_data, g, targets)
        new = _model(result.data)
        _assert_gdp(new, wide_base, g)
        for G, f in spec:
            np.testing.assert_allclose(_va_share(new, G), f * _va_share(wide_base, G), rtol=1e-8)
        _assert_household(new, wide_base)
        _assert_identities(result.data)
        assert 0 < result.diagnostics["iterations"] <= 12
        _assert_range(_solved_fd_scales(result, wide_base, g), *s_range)

    def test_three_sector_share(self, minimal_data_dict: dict) -> None:
        """3-sector, g = 1.25 with sector 0 share x0.95: targets met to 1e-8."""
        base = _model(minimal_data_dict)
        result = calibrate_static(minimal_data_dict, 1.25, [VAShareTarget([0], factor=0.95)])
        new = _model(result.data)
        _assert_gdp(new, base, 1.25)
        np.testing.assert_allclose(_va_share(new, [0]), 0.95 * _va_share(base, [0]), rtol=1e-8)
        _assert_household(new, base)

    def test_diagnostics_targets(self, case_c_fixed, wide_base: InputOutputModel) -> None:
        """diagnostics['targets'] lists each target in input order with base, target, achieved."""
        new = _model(case_c_fixed.data)
        entries = case_c_fixed.diagnostics["targets"]
        assert len(entries) == 2
        for entry, (G, f) in zip(entries, WIDE_FIXED_CASES["C"][1]):
            assert entry["kind"] == "va_share"
            np.testing.assert_allclose(entry["base"], _va_share(wide_base, G), rtol=1e-10)
            np.testing.assert_allclose(entry["target"], f * _va_share(wide_base, G), rtol=1e-10)
            np.testing.assert_allclose(entry["achieved"], _va_share(new, G), rtol=1e-8)

    def test_factor_and_share_forms_agree(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """A share target stated as factor or as the equivalent share gives the same table."""
        share = 1.05 * _va_share(wide_base, [0, 1])
        by_factor = calibrate_static(wide_data, CASE_B, [VAShareTarget([0, 1], factor=1.05)])
        by_share = calibrate_static(wide_data, CASE_B, [VAShareTarget([0, 1], share=share)])
        _assert_flows_close(by_factor.data, by_share.data)

    def test_index_label_mask_agree(self, wide_data: dict) -> None:
        """Selecting sectors by index, label or boolean mask gives the same table."""
        mask = np.zeros(12, dtype=bool)
        mask[[0, 1]] = True
        results = [
            calibrate_static(wide_data, CASE_B, [VAShareTarget(sel, factor=1.05)])
            for sel in ([0, 1], ["R0:s0", "R0:s1"], mask)
        ]
        _assert_flows_close(results[0].data, results[1].data)
        _assert_flows_close(results[0].data, results[2].data)

    def test_scalar_and_mapping_agree(self, wide_data: dict) -> None:
        """gdp_factor 1.3 and {R0: 1.3, R1: 1.3} give the same table."""
        targets = [VAShareTarget([0, 1], factor=1.08), VAShareTarget([2], factor=0.94)]
        a = calibrate_static(wide_data, 1.3, targets)
        b = calibrate_static(wide_data, {"R0": 1.3, "R1": 1.3}, targets)
        _assert_flows_close(a.data, b.data)

    def test_free_region(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """A region mapped to None gets no GDP row and its resulting GDP is reported."""
        g = {"R0": 1.2, "R1": None}
        targets = [VAShareTarget([0, 1], factor=1.05)]
        _, _, resolved, _, _, _, _, kinds = _white_box_fixed(wide_data, g, targets)
        np.testing.assert_array_equal(resolved.gdp_targeted, [True, False])
        np.testing.assert_allclose(resolved.g, [1.2, 1.0])
        assert "gdp:R0" in kinds
        assert "gdp:R1" not in kinds

        result = calibrate_static(wide_data, g, targets)
        new = _model(result.data)
        np.testing.assert_allclose(_gdp(new)[0], 1.2 * _gdp(wide_base)[0], rtol=1e-8)
        np.testing.assert_allclose(result.gdp_calibrated, _gdp(new), rtol=1e-8)
        np.testing.assert_allclose(_va_share(new, [0, 1]), 1.05 * _va_share(wide_base, [0, 1]), rtol=1e-8)

    def test_overlapping_groups(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Overlapping groups {0, 1} and {1, 2} are both hit."""
        result = calibrate_static(
            wide_data, 1.3, [VAShareTarget([0, 1], factor=1.05), VAShareTarget([1, 2], factor=1.03)]
        )
        new = _model(result.data)
        np.testing.assert_allclose(_va_share(new, [0, 1]), 1.05 * _va_share(wide_base, [0, 1]), rtol=1e-8)
        np.testing.assert_allclose(_va_share(new, [1, 2]), 1.03 * _va_share(wide_base, [1, 2]), rtol=1e-8)
        _assert_gdp(new, wide_base, 1.3)


# Output targets
class TestOutputTargets:
    """Gross-output factor and within-parent share targets."""

    def test_output_factor(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Output of {2, 3} x1.5 with case B: output x1.5, s in [0.578, 1.418]."""
        result = calibrate_static(wide_data, CASE_B, [OutputTarget([2, 3], factor=1.5)])
        new = _model(result.data)
        np.testing.assert_allclose(new.x0[[2, 3]].sum(), 1.5 * wide_base.x0[[2, 3]].sum(), rtol=1e-8)
        _assert_gdp(new, wide_base, CASE_B)
        _assert_household(new, wide_base)
        assert result.diagnostics["iterations"] <= 12
        _assert_range(_solved_fd_scales(result, wide_base, CASE_B), 0.578, 1.418)
        entry = result.diagnostics["targets"][0]
        assert entry["kind"] == "output"
        np.testing.assert_allclose(entry["achieved"], new.x0[[2, 3]].sum(), rtol=1e-8)

    def test_output_share_within_parent(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Output share of {0} within {0, 1} = 0.60, g = 1.3: s in [0.559, 1.527]."""
        result = calibrate_static(wide_data, 1.3, [OutputTarget([0], share=0.6, within=[0, 1])])
        new = _model(result.data)
        np.testing.assert_allclose(new.x0[0] / new.x0[[0, 1]].sum(), 0.6, rtol=1e-8)
        _assert_gdp(new, wide_base, 1.3)
        assert result.diagnostics["iterations"] <= 12
        _assert_range(_solved_fd_scales(result, wide_base, 1.3), 0.559, 1.527)

    def test_within_factor_and_share_agree(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """With within, factor multiplies the base share and agrees with the share form."""
        base_share = wide_base.x0[0] / wide_base.x0[[0, 1]].sum()
        a = calibrate_static(wide_data, 1.3, [OutputTarget([0], share=0.6, within=[0, 1])])
        b = calibrate_static(wide_data, 1.3, [OutputTarget([0], factor=0.6 / base_share, within=[0, 1])])
        _assert_flows_close(a.data, b.data)

    def test_output_factor_may_span_regions(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """An output factor target without within may span regions."""
        result = calibrate_static(wide_data, CASE_B, [OutputTarget([5, 6], factor=1.2)])
        new = _model(result.data)
        np.testing.assert_allclose(new.x0[[5, 6]].sum(), 1.2 * wide_base.x0[[5, 6]].sum(), rtol=1e-8)

    def test_redundant_pair_raises(self, wide_data: dict) -> None:
        """The same output target twice raises linearly dependent."""
        with pytest.raises(CalibrationError, match="linearly dependent"):
            calibrate_static(
                wide_data, CASE_B, [OutputTarget([2, 3], factor=1.5), OutputTarget([2, 3], factor=1.5)]
            )


# Final-demand targets
class TestFinalDemandTargets:
    """Final-demand-to-GDP ratio targets and hold_final_demand_ratios."""

    def test_government_ratio(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Government/GDP of R0 = 0.18 (base 0.148), g = 1.3: s in [0.928, 1.217]."""
        np.testing.assert_allclose(_fd_ratio(wide_base, "government", 0), 0.148, atol=5e-4)
        result = calibrate_static(wide_data, 1.3, [FinalDemandTarget("government", "R0", ratio=0.18)])
        new = _model(result.data)
        np.testing.assert_allclose(_fd_ratio(new, "government", 0), 0.18, rtol=1e-8)
        _assert_gdp(new, wide_base, 1.3)
        _assert_household(new, wide_base)
        assert result.diagnostics["iterations"] <= 12
        _assert_range(_solved_fd_scales(result, wide_base, 1.3), 0.928, 1.217)
        entry = result.diagnostics["targets"][0]
        assert entry["kind"] == "final_demand"
        np.testing.assert_allclose(entry["target"], 0.18, rtol=1e-12)

    def test_factor_and_ratio_agree(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """A factor on the base ratio gives the same table as the equivalent ratio."""
        f = 0.18 / _fd_ratio(wide_base, "government", 0)
        a = calibrate_static(wide_data, 1.3, [FinalDemandTarget("government", "R0", ratio=0.18)])
        b = calibrate_static(wide_data, 1.3, [FinalDemandTarget("government", "R0", factor=f)])
        _assert_flows_close(a.data, b.data)

    def test_region_none_expands(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """region=None targets every region and expands to one diagnostics entry per region."""
        result = calibrate_static(wide_data, 1.3, [FinalDemandTarget("investment", factor=1.05)])
        new = _model(result.data)
        for r in range(2):
            np.testing.assert_allclose(
                _fd_ratio(new, "investment", r), 1.05 * _fd_ratio(wide_base, "investment", r), rtol=1e-8
            )
        entries = result.diagnostics["targets"]
        assert len(entries) == 2
        assert all(e["kind"] == "final_demand" for e in entries)

    def test_hold_ratios(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """B + output {2, 3} x1.35, all ratios held: six ratios unchanged, s in [0.669, 1.481]."""
        result = calibrate_static(
            wide_data, CASE_B, [OutputTarget([2, 3], factor=1.35)], hold_final_demand_ratios=True
        )
        new = _model(result.data)
        for cat in ("government", "investment", "exports"):
            for r in range(2):
                np.testing.assert_allclose(_fd_ratio(new, cat, r), _fd_ratio(wide_base, cat, r), rtol=1e-8)
        np.testing.assert_allclose(new.x0[[2, 3]].sum(), 1.35 * wide_base.x0[[2, 3]].sum(), rtol=1e-8)
        _assert_gdp(new, wide_base, CASE_B)
        assert result.diagnostics["iterations"] <= 12
        _assert_range(_solved_fd_scales(result, wide_base, CASE_B), 0.669, 1.481)
        entries = result.diagnostics["targets"]
        assert len(entries) == 7
        assert entries[0]["kind"] == "output"
        assert all(e["kind"] == "final_demand" for e in entries[1:])

    def test_redundant_pair_raises(self, wide_data: dict) -> None:
        """The same ratio target twice raises linearly dependent."""
        t = FinalDemandTarget("government", "R0", ratio=0.18)
        with pytest.raises(CalibrationError, match="linearly dependent"):
            calibrate_static(wide_data, 1.3, [t, t])


# Bounds
class TestBounds:
    """Bounds on final-demand scales are enforced inside the solve."""

    def test_case_f_bound_5(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """g = (1, 3), bound 5: scales within [0.2, 5], 35 of 77 at the bound, warning recorded."""
        g = {"R0": 1.0, "R1": 3.0}
        result = calibrate_static(wide_data, g, max_scale_factor=5.0)
        s = _solved_fd_scales(result, wide_base, g)
        assert s.size == 77
        assert np.all(s >= 0.2 * (1 - 1e-9)) and np.all(s <= 5.0 * (1 + 1e-9))
        at_bound = np.sum((s <= 0.2 * (1 + 1e-9)) | (s >= 5.0 * (1 - 1e-9)))
        assert at_bound == 35
        assert result.diagnostics["n_scales_at_bound"] == 35
        assert result.diagnostics["iterations"] <= 12
        assert len(result.diagnostics["warnings"]) > 0
        _assert_gdp(_model(result.data), wide_base, g)

    def test_case_f_bound_3_raises(self, wide_data: dict) -> None:
        """g = (1, 3) at bound 3 raises no table within."""
        with pytest.raises(CalibrationError, match="no table within"):
            calibrate_static(wide_data, {"R0": 1.0, "R1": 3.0}, max_scale_factor=3.0)

    def test_case_g_bound_10_raises(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Share {0} = 0.6 at bound 10 raises no table within."""
        with pytest.raises(CalibrationError, match="no table within"):
            calibrate_static(wide_data, 1.0, [VAShareTarget([0], share=0.6)])

    def test_case_g_unbounded_returns(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Share {0} = 0.6 with no bound returns, s in [0.021, 6.17]."""
        result = calibrate_static(
            wide_data, 1.0, [VAShareTarget([0], share=0.6)],
            max_scale_factor=None, max_technology_factor=None,
        )
        new = _model(result.data)
        np.testing.assert_allclose(_va_share(new, [0]), 0.6, rtol=1e-8)
        _assert_gdp(new, wide_base, 1.0)
        _assert_range(_solved_fd_scales(result, wide_base, 1.0), 0.021, 6.17, atol=5e-3)

    def test_case_h_raises(self, wide_data: dict) -> None:
        """Share {0} x6 raises with the default bound and without bounds."""
        with pytest.raises(CalibrationError, match="no table within"):
            calibrate_static(wide_data, 1.0, [VAShareTarget([0], factor=6.0)])
        with pytest.raises(CalibrationError, match="not reachable"):
            calibrate_static(
                wide_data, 1.0, [VAShareTarget([0], factor=6.0)],
                max_scale_factor=None, max_technology_factor=None,
            )


# Household condition
class TestHousehold:
    """The household consumption-to-income ratio is held, so savings behaviour carries over."""

    @pytest.mark.parametrize("solve_technology", MODES)
    @pytest.mark.parametrize("factory", [_make_wide_data_dict, _make_bilateral_data_dict])
    def test_savings_preserved(self, factory, solve_technology: bool) -> None:
        """g = (1.2, 1.5): savings_rate_r, mpc_r and wedge/income equal the base model's."""
        data = factory()
        base = _model(data)
        g = dict(zip(base.region_labels, (1.2, 1.5)))
        result = calibrate_static(data, g, solve_technology=solve_technology)
        new = _model(result.data)
        _assert_gdp(new, base, g)
        np.testing.assert_allclose(new.savings_rate_r, base.savings_rate_r, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(new.mpc_r, base.mpc_r, rtol=1e-8)
        np.testing.assert_allclose(
            new._baseline_income_wedge_r / new.base_household_income_r,
            base._baseline_income_wedge_r / base.base_household_income_r,
            rtol=1e-8, atol=1e-12,
        )
        _assert_household(new, base)

    def test_closed_economy_drops_household_row(self) -> None:
        """Closed consumption-only economy: household row dropped, g = 1.5 is uniform."""
        data = _closed_economy()
        result = calibrate_static(data, 1.5)
        assert "household:Region0" in result.diagnostics["dropped_rows"]
        for key in FLOW_KEYS:
            np.testing.assert_allclose(result.data[key], 1.5 * np.asarray(data[key]), rtol=1e-10, err_msg=key)
        np.testing.assert_allclose(result.scales, 1.5, rtol=1e-10)

    def test_savings_rate_by_skill_warns(self, skill_data_dict: dict) -> None:
        """Skill fixture with savings_rate_by_skill and a share target returns with the warning."""
        config = ModelConfig(savings_rate_by_skill=np.array([0.05, 0.10, 0.20]))
        base = _model(skill_data_dict)
        result = calibrate_static(skill_data_dict, 1.2, [VAShareTarget([0], factor=1.05)], config=config)
        new = _model(result.data)
        _assert_household(new, base)
        np.testing.assert_allclose(_va_share(new, [0]), 1.05 * _va_share(base, [0]), rtol=1e-8)
        assert any("savings_rate_by_skill" in w for w in result.diagnostics["warnings"])


# Given technology
def _wide_new_A(wide_base: InputOutputModel) -> np.ndarray:
    """Return the wide fixture's A with row 3 scaled by 0.7."""
    new_A = wide_base.A.copy()
    new_A[3] *= 0.7
    return new_A


class TestTechnologyGiven:
    """A user-supplied coefficient matrix is built into the new table."""

    @pytest.mark.parametrize("closure, s_range", [
        ("proportional", (0.968, 1.035)),
        ("profits", (0.971, 1.038)),
    ])
    def test_new_A(self, closure: str, s_range, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Row 3 x0.7, g = 1.3: targets hit, A equals new_A, identities hold, stationary."""
        new_A = _wide_new_A(wide_base)
        result = calibrate_static(wide_data, 1.3, new_A=new_A, value_added_closure=closure)
        new = _model(result.data)
        _assert_gdp(new, wide_base, 1.3)
        _assert_household(new, wide_base)
        np.testing.assert_allclose(result.A, new_A, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(new.A, new_A, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(new.imp_share, wide_base.imp_share, rtol=1e-10)
        _assert_identities(result.data)
        assert _drift(result.data) <= 1e-6
        assert result.diagnostics["iterations"] <= 12
        _assert_range(_solved_fd_scales(result, wide_base, 1.3), *s_range)

        coeffs_new = np.stack([new.l0, new.cap0, new.tax0, new.profits0]) / new.x0
        coeffs_base = np.stack([wide_base.l0, wide_base.cap0, wide_base.tax0, wide_base.profits0]) / wide_base.x0
        if closure == "proportional":
            np.testing.assert_allclose(
                coeffs_new / coeffs_new.sum(axis=0), coeffs_base / coeffs_base.sum(axis=0), rtol=1e-8
            )
        else:
            np.testing.assert_allclose(coeffs_new[:3], coeffs_base[:3], rtol=1e-8)
            np.testing.assert_allclose(new.l0.sum() / wide_base.l0.sum(), 1.279, atol=5e-4)
        np.testing.assert_allclose(
            coeffs_new.sum(axis=0), 1.0 - new_A.sum(axis=0) - wide_base.imp_share, rtol=1e-8
        )

    @pytest.mark.parametrize("kind", ["negative", "shape", "column_sum"])
    def test_invalid_new_A(self, kind: str, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Negative entries, wrong shape or a column sum >= 1 raise new_A."""
        new_A = wide_base.A.copy()
        if kind == "negative":
            new_A[0, 1] = -0.01
        elif kind == "shape":
            new_A = new_A[:11, :11]
        else:
            new_A[:, 0] *= 1.05 / new_A[:, 0].sum()
        with pytest.raises(CalibrationError, match="new_A"):
            calibrate_static(wide_data, 1.3, new_A=new_A)

    def test_inactive_sector_must_stay_zero(self, inactive_sector_data_dict: dict) -> None:
        """new_A with a non-zero coefficient in an inactive sector's column raises new_A."""
        base = _model(inactive_sector_data_dict)
        new_A = base.A.copy()
        new_A[0, 3] = 0.1
        with pytest.raises(CalibrationError, match="new_A"):
            calibrate_static(inactive_sector_data_dict, 1.2, new_A=new_A)


# Productivity
class TestProductivity:
    """Labour and capital productivity lower factor costs per unit; profits absorb the rest."""

    def test_labour_productivity(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """labour_productivity=1.25, g = 1.3: zero iterations, GDP x1.3, wage bill x1.04."""
        result = calibrate_static(wide_data, 1.3, labour_productivity=1.25)
        new = _model(result.data)
        assert result.diagnostics["iterations"] == 0
        _assert_gdp(new, wide_base, 1.3)
        for J in wide_base.region_sector_indices:
            np.testing.assert_allclose(new.l0[J].sum() / wide_base.l0[J].sum(), 1.04, rtol=1e-8)
        np.testing.assert_allclose(new.l0 / new.x0, wide_base.l0 / wide_base.x0 / 1.25, rtol=1e-8)
        income_new = np.array([(new.l0 + new.profits0)[J].sum() for J in new.region_sector_indices])
        income_base = np.array([(wide_base.l0 + wide_base.profits0)[J].sum() for J in wide_base.region_sector_indices])
        np.testing.assert_allclose(income_new, 1.3 * income_base, rtol=1e-8)
        np.testing.assert_allclose(new.savings_rate_r, wide_base.savings_rate_r, rtol=1e-8)
        np.testing.assert_allclose(result.A, wide_base.A, rtol=1e-10, atol=1e-15)

    @pytest.mark.parametrize("argument", ["labour_productivity", "capital_productivity"])
    def test_forms_agree(self, argument: str, wide_data: dict) -> None:
        """Scalar, full mapping and array forms give the same table; unnamed sectors are 1."""
        labels = [f"R{n // 6}:s{n % 6}" for n in range(12)]
        forms = [1.25, {lbl: 1.25 for lbl in labels}, np.full(12, 1.25)]
        results = [calibrate_static(wide_data, 1.3, **{argument: f}) for f in forms]
        _assert_flows_close(results[0].data, results[1].data)
        _assert_flows_close(results[0].data, results[2].data)
        arr = np.ones(12)
        arr[1] = 1.25
        partial = calibrate_static(wide_data, 1.3, **{argument: {"R0:s1": 1.25}})
        full = calibrate_static(wide_data, 1.3, **{argument: arr})
        _assert_flows_close(partial.data, full.data)

    def test_capital_productivity(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """capital_productivity=1.25, g = 1.3: GDP x1.3, capital cost per unit /1.25."""
        result = calibrate_static(wide_data, 1.3, capital_productivity=1.25)
        new = _model(result.data)
        _assert_gdp(new, wide_base, 1.3)
        np.testing.assert_allclose(new.cap0 / new.x0, wide_base.cap0 / wide_base.x0 / 1.25, rtol=1e-8)
        np.testing.assert_allclose(new.l0 / new.x0, wide_base.l0 / wide_base.x0, rtol=1e-8)
        np.testing.assert_allclose(new.tax0 / new.x0, wide_base.tax0 / wide_base.x0, rtol=1e-8)
        np.testing.assert_allclose(new.savings_rate_r, wide_base.savings_rate_r, rtol=1e-8)
        _assert_household(new, wide_base)


# Solved technology
SOLVED_CASES = {
    "C":        (_make_wide_data_dict, CASE_B, [([0, 1], 1.05), ([8, 9], 0.95)],
                 (0.872, 1.121), (0.918, 1.061), 2e-3),
    "s4x2":     (_make_wide_data_dict, 1.3, [([4], 2.0)], (0.70, 2.29), (0.90, 1.11), 5e-3),
    "g13":      (_make_wide_data_dict, {"R0": 1.0, "R1": 3.0}, [], (0.55, 1.49), (0.49, 1.17), 5e-3),
    "3sector":  (_make_data_dict, 1.25, [([0], 0.5)], None, None, None),
}


class TestTechnologySolved:
    """solve_technology=True changes the input mix in RAS form alongside final demand."""

    @pytest.mark.parametrize("case", sorted(SOLVED_CASES))
    def test_solved_case(self, case: str) -> None:
        """Targets hit, input intensity and VA coefficients kept, RAS structure, stationary."""
        factory, g, spec, tech_range, fd_range, atol = SOLVED_CASES[case]
        data = factory()
        base = _model(data)
        targets = [VAShareTarget(G, factor=f) for G, f in spec]
        result = calibrate_static(data, g, targets, solve_technology=True)
        new = _model(result.data)
        assert result.diagnostics["mode"] == "solved"
        assert result.diagnostics["iterations"] <= 12

        _assert_gdp(new, base, g)
        for G, f in spec:
            np.testing.assert_allclose(_va_share(new, G), f * _va_share(base, G), rtol=1e-8)
        _assert_household(new, base)
        np.testing.assert_allclose(new.savings_rate_r, base.savings_rate_r, rtol=1e-8, atol=1e-12)
        _assert_identities(result.data)

        np.testing.assert_allclose(result.A, new.A, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(
            new.A.sum(axis=0) + new.imp_share, base.A.sum(axis=0) + base.imp_share, rtol=1e-8, atol=1e-12
        )
        for key in ("l0", "cap0", "tax0", "profits0"):
            np.testing.assert_allclose(
                getattr(new, key) / new.x0, getattr(base, key) / base.x0, rtol=1e-8, atol=1e-12, err_msg=key
            )

        ts = _technology_on_flows(result, base)
        assert np.all(ts >= (1.0 / 3.0) * (1 - 1e-9)) and np.all(ts <= 3.0 * (1 + 1e-9))
        gvec = _g_vector(g, base.region_labels)[base.region_map]
        nz = base.Z0 != 0
        np.testing.assert_allclose(
            (np.asarray(result.technology_scales) * gvec[None, :] * base.Z0)[nz], new.Z0[nz], rtol=1e-8
        )

        # RAS structure: log scales are a_i + b_j on unclipped non-zero cells.
        free = nz & (np.abs(np.log(np.where(nz, result.technology_scales, 1.0))) < np.log(3.0) - 1e-9)
        rows, cols = np.nonzero(free)
        X = np.zeros((rows.size, 2 * base.N))
        X[np.arange(rows.size), rows] = 1.0
        X[np.arange(rows.size), base.N + cols] = 1.0
        y = np.log(np.asarray(result.technology_scales)[free])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        assert np.max(np.abs(X @ coef - y)) <= 1e-8

        assert _drift(result.data) <= 1e-6
        if tech_range is not None:
            _assert_range(ts, *tech_range, atol=atol)
            _assert_range(_solved_fd_scales(result, base, g), *fd_range, atol=atol)

    @pytest.mark.parametrize("case", ["s4x2", "3sector"])
    def test_infeasible_in_fixed_mode(self, case: str) -> None:
        """Cases that solved technology reaches raise in fixed mode at the default bounds."""
        factory, g, spec, *_ = SOLVED_CASES[case]
        with pytest.raises(CalibrationError, match="no table within"):
            calibrate_static(factory(), g, [VAShareTarget(G, factor=f) for G, f in spec])

    def test_apply_technical_change_accepts_result(self, case_c_solved, wide_data: dict) -> None:
        """apply_technical_change(2, result.A) on a base-data model is accepted and the run ends."""
        m = _model(wide_data, n_periods=10)
        m.apply_technical_change(2, case_c_solved.A)
        res = m.run_model(validate=True)
        assert np.all(np.isfinite(res["gdp"]))


# Flow operator
FLOW_OPERATOR_CASES = {
    "wide":    (_make_wide_data_dict, CASE_B, lambda: _case_c_targets()),
    "3sector": (_make_data_dict, 1.25, lambda: [VAShareTarget([0], factor=0.5)]),
}


class TestFlowOperator:
    """The matrix-free flow operator agrees with its dense matrix."""

    @pytest.mark.parametrize("case", sorted(FLOW_OPERATOR_CASES))
    def test_operator_matches_dense(self, case: str) -> None:
        """adjoint and gram(d) for random d agree with the dense matrix assembled from apply."""
        factory, g, targets = FLOW_OPERATOR_CASES[case]
        acc, _, _, op, h, w, L, kinds = _white_box_flows(factory(), g, targets())
        N, R = acc.N, acc.R
        assert isinstance(op, _FlowOperator)
        assert op.n == N * N + 2 * N + 5 * N * R
        assert op.m == h.size == len(kinds)
        assert w.shape == L.shape == (op.n,)
        P = _dense(op)
        rng = np.random.default_rng(7)
        lam = rng.standard_normal(op.m)
        d = rng.uniform(0.1, 2.0, op.n)
        s = rng.uniform(0.5, 1.5, op.n)
        np.testing.assert_allclose(op.apply(s), P @ s, rtol=1e-12, atol=1e-12 * np.abs(P).sum())
        np.testing.assert_allclose(op.adjoint(lam), P.T @ lam, rtol=1e-12, atol=1e-12 * np.abs(P).max())
        G = (P * d) @ P.T
        np.testing.assert_allclose(op.gram(d), G, rtol=1e-12, atol=1e-12 * np.abs(G).max())

    @pytest.mark.parametrize("case", sorted(FLOW_OPERATOR_CASES))
    def test_dense_and_flow_solutions_agree(self, case: str) -> None:
        """The solve through _DenseOperator equals the solve through _FlowOperator to 1e-9."""
        factory, g, targets = FLOW_OPERATOR_CASES[case]
        _, _, _, op, h, w, L, _ = _white_box_flows(factory(), g, targets())
        dense = _DenseOperator(_dense(op))
        assert (dense.m, dense.n) == (op.m, op.n)
        s_flow, _, _ = _solve_scales(op, h, w, L, tol=1e-10, max_iter=100)
        s_dense, _, _ = _solve_scales(dense, h, w, L, tol=1e-10, max_iter=100)
        np.testing.assert_allclose(s_dense, s_flow, rtol=1e-9, atol=1e-9)


# Least change
class TestLeastChange:
    """The solution is the relative-entropy minimum: w ln s lies in the row space of P."""

    @pytest.mark.parametrize("solved", MODES)
    def test_optimality(self, solved: bool, wide_data: dict) -> None:
        """KKT residual <= 1e-8 x norm; 20 null-space perturbations never lower the objective."""
        builder = _white_box_flows if solved else _white_box_fixed
        _, _, _, op, h, w, L, _ = builder(wide_data, CASE_B, _case_c_targets())
        s, _, _ = _solve_scales(op, h, w, L, tol=1e-10, max_iter=100)
        P = _dense(op)
        free = (w > 0) & (np.abs(np.log(s)) < L - 1e-9)
        rhs = (w * np.log(s))[free]
        lam, *_ = np.linalg.lstsq(P[:, free].T, rhs, rcond=None)
        assert np.linalg.norm(P[:, free].T @ lam - rhs) <= 1e-8 * np.linalg.norm(rhs)

        active = w > 0

        def objective(x: np.ndarray) -> float:
            xa, wa = x[active], w[active]
            return float(np.sum(wa * (xa * np.log(xa) - xa + 1.0)))

        _, sv, vt = np.linalg.svd(P[:, free])
        null = vt[np.sum(sv > 1e-10 * sv[0]):].T
        f0 = objective(s)
        rng = np.random.default_rng(0)
        for _ in range(20):
            d = np.zeros_like(s)
            d[free] = null @ rng.standard_normal(null.shape[1])
            eps = 0.01 / np.max(np.abs(d[free] / s[free]))
            s2 = s + eps * d
            np.testing.assert_allclose(P @ s2, P @ s, atol=1e-9)
            assert objective(s2) >= f0 - 1e-12 * max(1.0, abs(f0))


# Solver
class TestSolver:
    """The bounded dual Newton solver on dense known answers and a feasibility cross-check."""

    def test_known_answer(self) -> None:
        """P = [[0.5, 0.5]], w = [0.5, 0.5], h = [2]: s = [2, 2] at bound 10."""
        op = _DenseOperator(np.array([[0.5, 0.5]]))
        s, it, res = _solve_scales(op, np.array([2.0]), np.array([0.5, 0.5]),
                                   np.full(2, np.log(10.0)), tol=1e-10, max_iter=100)
        np.testing.assert_allclose(s, [2.0, 2.0], rtol=1e-10)
        assert it > 0
        assert res <= 1e-10

    def test_bound_binds(self) -> None:
        """The same problem at bound 1.5 raises no table within."""
        op = _DenseOperator(np.array([[0.5, 0.5]]))
        with pytest.raises(CalibrationError, match="no table within"):
            _solve_scales(op, np.array([2.0]), np.array([0.5, 0.5]),
                          np.full(2, np.log(1.5)), tol=1e-10, max_iter=100)

    def test_duplicate_rows_unsatisfied(self) -> None:
        """Duplicate rows not met by the reference raise linearly dependent."""
        op = _DenseOperator(np.array([[0.5, 0.5], [0.5, 0.5]]))
        with pytest.raises(CalibrationError, match="linearly dependent"):
            _solve_scales(op, np.array([2.0, 2.0]), np.array([0.5, 0.5]),
                          np.full(2, np.log(10.0)), tol=1e-10, max_iter=100)

    def test_duplicate_rows_satisfied(self) -> None:
        """Duplicate rows already met by the reference return s = 1 in zero iterations."""
        op = _DenseOperator(np.array([[0.5, 0.5], [0.5, 0.5]]))
        s, it, _ = _solve_scales(op, np.array([1.0, 1.0]), np.array([0.5, 0.5]),
                                 np.full(2, np.log(10.0)), tol=1e-10, max_iter=100)
        np.testing.assert_allclose(s, 1.0)
        assert it == 0

    def test_unreachable_without_bounds(self) -> None:
        """P = [[1, 1]], h = [-1] with no bounds raises not reachable."""
        op = _DenseOperator(np.array([[1.0, 1.0]]))
        with pytest.raises(CalibrationError, match="not reachable"):
            _solve_scales(op, np.array([-1.0]), np.array([1.0, 1.0]),
                          np.full(2, 50.0), tol=1e-10, max_iter=100)

    def test_dense_operator(self) -> None:
        """_DenseOperator implements apply, adjoint and gram of its matrix."""
        rng = np.random.default_rng(3)
        P = rng.standard_normal((3, 5))
        op = _DenseOperator(P)
        assert (op.m, op.n) == (3, 5)
        s, lam, d = rng.standard_normal(5), rng.standard_normal(3), rng.uniform(0.1, 1.0, 5)
        np.testing.assert_allclose(op.apply(s), P @ s, rtol=1e-12)
        np.testing.assert_allclose(op.adjoint(lam), P.T @ lam, rtol=1e-12)
        np.testing.assert_allclose(op.gram(d), (P * d) @ P.T, rtol=1e-12)

    def test_feasibility_cross_check(self, wide_data: dict) -> None:
        """10 random target sets agree with a projected-gradient feasibility test over the box."""
        acc = _read_accounts(wide_data, config=None)
        tech = _prepare_technology(acc)
        decided = 0
        for seed in range(10):
            rng = np.random.default_rng(seed)
            g = rng.uniform(0.8, 2.5, size=2)
            bound = float(rng.choice([1.5, 2.0, 3.0, 5.0, 10.0]))
            targets = []
            for _ in range(int(rng.integers(1, 3))):
                r = int(rng.integers(0, 2))
                group = sorted(int(k) + 6 * r for k in rng.choice(6, size=int(rng.integers(1, 3)), replace=False))
                targets.append(VAShareTarget(group, factor=float(rng.uniform(0.6, 1.6))))
            resolved = _resolve_targets(acc, {"R0": float(g[0]), "R1": float(g[1])}, targets)
            op, h, w, L, _ = _build_fixed(acc, tech, resolved, max_scale_factor=bound)
            active = w > 0
            np.testing.assert_allclose(L[active], np.log(bound), rtol=1e-12)
            lo = np.where(active, np.exp(-L), 1.0)
            hi = np.where(active, np.exp(L), 1.0)
            P = _dense(op)
            box = _box_residual(P, h, lo, hi)
            try:
                s, _, max_res = _solve_scales(op, h, w, L, tol=1e-10, max_iter=100)
                solved = True
            except CalibrationError:
                solved = False
            if solved:
                assert np.all(s >= lo * (1 - 1e-12)) and np.all(s <= hi * (1 + 1e-12))
                assert max_res <= 1e-10
                assert np.max(np.abs(P @ s - h)) <= 1e-9
            else:
                assert box > 1e-4
            if box < 1e-7:
                assert solved
            decided += int(solved or box > 1e-4)
        assert decided >= 5


# Steady state
STEADY_SETTINGS = [
    {"prod_function": "leontief"},
    {"prod_function": "leontief.adapted"},
    {"prod_function": "linear"},
    {"household_closure_mode": "return_to_base"},
    {"household_closure_mode": "scarred"},
    {"household_closure_mode": "frozen"},
    {"subsistence_shares": 0.3},
    {"investment_closure": "savings_driven"},
    {"investment_closure": "accelerator"},
    {"gov_income_elasticity": 0.5},
    {"firm_priority": "yes"},
    {"price_passthrough_enabled": True},
    {"import_flexibility": 0.5},
    {"row_supply_cap": 0.5},
    {"export_pull": 0.5},
]


class TestSteadyState:
    """Calibrated tables are stationary for 20 unshocked periods under the model's options."""

    @pytest.mark.parametrize("solved", MODES)
    @pytest.mark.parametrize("settings", STEADY_SETTINGS, ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()))
    def test_case_c_stationary(self, settings: dict, solved: bool, case_c_fixed, case_c_solved,
                               wide_data: dict) -> None:
        """Case C table (fixed, solved) drifts <= 1e-6 with validate=True; the base does not."""
        assert _drift(wide_data, **settings) <= 1e-6
        result = case_c_solved if solved else case_c_fixed
        assert _drift(result.data, **settings) <= 1e-6

    @pytest.mark.parametrize("solve_technology", MODES)
    def test_klems_stationary(self, solve_technology: bool, klems_data_dict: dict) -> None:
        """A calibrated KLEMS fixture is stationary under prod_function='klems'."""
        result = calibrate_static(
            klems_data_dict, 1.3, [VAShareTarget([0], factor=1.05)],
            solve_technology=solve_technology,
            config=ModelConfig(prod_function="klems", time_frequency="quarterly"),
        )
        assert "l0_by_skill" in result.data
        assert _drift(klems_data_dict, prod_function="klems") <= 1e-6
        assert _drift(result.data, prod_function="klems") <= 1e-6


# Stationarity diagnostic
class TestStationarityDiagnostic:
    """The measured baseline drift on the base and calibrated tables."""

    def test_wide_no_drift(self, wide_data: dict) -> None:
        """Wide fixture under a Leontief config: both drifts <= 1e-6 and no warning."""
        result = calibrate_static(wide_data, CASE_B, config=ModelConfig(prod_function="leontief"))
        assert result.diagnostics["baseline_drift_base"] <= 1e-6
        assert result.diagnostics["baseline_drift_calibrated"] <= 1e-6
        assert result.diagnostics["warnings"] == []
        assert result.diagnostics["essential_input_changes"] is None

    def test_essential_input_changes(self, wide_data: dict) -> None:
        """Under leontief.adapted case B reclassifies essential inputs and warns with the remedy."""
        result = calibrate_static(wide_data, CASE_B, config=ModelConfig(prod_function="leontief.adapted"))
        assert result.diagnostics["essential_input_changes"] > 0
        assert any("set_essential_inputs" in w for w in result.diagnostics["warnings"])

    def test_income_tax_drift(self, wide_data: dict) -> None:
        """Under "shift" a tax of 0.1 moves the baseline: both drifts > 1e-3 and a drift warning."""
        result = calibrate_static(
            wide_data, CASE_B,
            config=ModelConfig(income_tax_rate=0.1, household_rate_mode="shift"),
        )
        assert result.diagnostics["baseline_drift_base"] > 1e-3
        assert result.diagnostics["baseline_drift_calibrated"] > 1e-3
        assert any("drifts" in w for w in result.diagnostics["warnings"])

    def test_income_tax_no_drift_in_benchmark_mode(self, wide_data: dict) -> None:
        """Under the default benchmark mode a tax of 0.1 holds in the base year: drifts <= 1e-6."""
        result = calibrate_static(wide_data, CASE_B, config=ModelConfig(income_tax_rate=0.1))
        assert result.diagnostics["baseline_drift_base"] <= 1e-6
        assert result.diagnostics["baseline_drift_calibrated"] <= 1e-6
        assert not any("drifts" in w for w in result.diagnostics["warnings"])

    def test_switched_off(self, wide_data: dict) -> None:
        """check_stationarity=False reports None for both drifts."""
        result = calibrate_static(wide_data, CASE_B, check_stationarity=False)
        assert result.diagnostics["baseline_drift_base"] is None
        assert result.diagnostics["baseline_drift_calibrated"] is None


# Dynamic homogeneity
class TestDynamicHomogeneity:
    """Shock responses relative to baseline are identical on the base and the x1.7 table."""

    @pytest.fixture(scope="class")
    def scaled_data(self, wide_data: dict) -> dict:
        """Return the wide fixture calibrated to uniform growth 1.7."""
        return calibrate_static(wide_data, 1.7).data

    @pytest.mark.parametrize("shock", ["consumption", "input_availability"])
    @pytest.mark.parametrize("prod_function", ["leontief", "leontief.adapted", "linear"])
    def test_relative_paths_equal(self, prod_function: str, shock: str, wide_data: dict,
                                  scaled_data: dict) -> None:
        """gdp / gdp[0] agrees to 1e-9 under a 40% shock in periods 2-7."""
        paths = []
        for data in (wide_data, scaled_data):
            m = _model(data, n_periods=12, prod_function=prod_function)
            if shock == "consumption":
                m.apply_consumption_shock(start=2, duration=6, intensity=0.4)
            else:
                for t in range(2, 8):
                    m.apply_input_availability_shock("R0:s1", t, 0.4)
            res = m.run_model(validate=True)
            paths.append(res["gdp"] / res["gdp"][0])
        assert np.min(paths[0]) < 0.99
        np.testing.assert_allclose(paths[1], paths[0], rtol=1e-9, atol=1e-9)


# Validation
class TestValidation:
    """Every row of the error table raises CalibrationError with its substring."""

    def test_error_is_value_error(self) -> None:
        """CalibrationError is a ValueError."""
        assert issubclass(CalibrationError, ValueError)

    def test_could_not_be_loaded(self, wide_data: dict) -> None:
        """Data the loader rejects raises could not be loaded."""
        d = copy.deepcopy(wide_data)
        d["l0"] = d["l0"][:-1]
        with pytest.raises(CalibrationError, match="could not be loaded"):
            calibrate_static(d, 1.2)

    def test_final_demand_shape(self, wide_data: dict) -> None:
        """exp_vec given as (N,) on the two-region fixture raises final-demand shape."""
        d = copy.deepcopy(wide_data)
        d["exp_vec"] = d["exp_vec"].sum(axis=1)
        with pytest.raises(CalibrationError, match="final-demand shape"):
            calibrate_static(d, 1.2)

    def test_new_A(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """An invalid new_A raises new_A."""
        with pytest.raises(CalibrationError, match="new_A"):
            calibrate_static(wide_data, 1.2, new_A=-wide_base.A)

    @pytest.mark.parametrize("argument", ["labour_productivity", "capital_productivity"])
    @pytest.mark.parametrize("value", [
        0.0, -1.25, np.inf, np.nan, np.full(11, 1.1), np.array([1.1] * 11 + [0.0]),
        {"nope": 1.1}, {"R0:s0": -1.0},
    ], ids=["zero", "negative", "inf", "nan", "short", "array_zero", "unknown_label", "mapping_negative"])
    def test_productivity(self, argument: str, value, wide_data: dict) -> None:
        """Non-positive, non-finite, wrong-length or unknown-label productivity is rejected."""
        with pytest.raises(CalibrationError, match="productivity"):
            calibrate_static(wide_data, 1.2, **{argument: value})

    def test_singular(self) -> None:
        """Z0 = [[0, 5], [5, 0]] with zero value added raises singular."""
        with pytest.raises(CalibrationError, match="singular"):
            calibrate_static(_singular_economy(), 1.2)

    def test_singular_with_positive_gdp(self) -> None:
        """A closed zero-value-added block next to a normal sector raises singular."""
        d = _singular_economy()
        d["sector_labels"] = ["a", "b", "c"]
        d["Z0"] = np.array([[0., 5., 0.], [5., 0., 0.], [0., 0., 0.]], dtype=np.float64)
        for key in ("cap0", "tax0", "imp0", "profits0"):
            d[key] = np.zeros(3, dtype=np.float64)
        d["l0"] = np.array([0., 0., 10.], dtype=np.float64)
        for key in FD_KEYS:
            d[key] = np.zeros((3, 1), dtype=np.float64)
        d["cons_vec"][2, 0] = 10.0
        with pytest.raises(CalibrationError, match="singular"):
            calibrate_static(d, 1.2)

    @pytest.mark.parametrize("gdp_factor", [
        "1.2", True, 0.0, -1.2, [1.2, 1.3], {"R0": 1.2}, {"R0": 1.2, "R1": 1.2, "R2": 1.2},
        {"R0": 1.2, "R1": "x"}, {"R0": 0.0, "R1": 1.2}, {"R0": None, "R1": None},
    ], ids=["str", "bool", "zero", "negative", "list", "missing_key", "extra_key", "str_value",
            "zero_value", "all_none"])
    def test_gdp_factor(self, gdp_factor, wide_data: dict) -> None:
        """Invalid gdp_factor values raise gdp_factor."""
        with pytest.raises(CalibrationError, match="gdp_factor"):
            calibrate_static(wide_data, gdp_factor)

    def test_gdp_factor_labels_not_unique(self, wide_data: dict) -> None:
        """Data with repeated region labels is rejected by the loader, naming region_labels."""
        d = copy.deepcopy(wide_data)
        d["region_labels"] = ["R", "R"]
        with pytest.raises(CalibrationError, match="region_labels must be unique"):
            calibrate_static(d, {"R": 1.2})

    def test_base_gdp(self) -> None:
        """A targeted region whose base GDP is zero raises base GDP."""
        with pytest.raises(CalibrationError, match="base GDP"):
            calibrate_static(_zero_gdp_region(), {"Region0": 1.2, "Region1": 1.2})

    @pytest.mark.parametrize("make", [
        lambda: VAShareTarget([], factor=1.1),
        lambda: VAShareTarget([0, 0], factor=1.1),
        lambda: VAShareTarget([12], factor=1.1),
        lambda: VAShareTarget([-1], factor=1.1),
        lambda: VAShareTarget([0.0], factor=1.1),
        lambda: VAShareTarget(["nope"], factor=1.1),
        lambda: VAShareTarget(["s1"], factor=1.1),
        lambda: VAShareTarget(["R0:s0", "R0:s0"], factor=1.1),
        lambda: VAShareTarget([0, "R0:s1"], factor=1.1),
        lambda: VAShareTarget([True, False] + [False] * 10, factor=1.1),
        lambda: VAShareTarget(np.zeros(12, dtype=bool), factor=1.1),
        lambda: VAShareTarget(np.ones(11, dtype=bool), factor=1.1),
        lambda: OutputTarget([2], share=0.5, within=[0, 1]),
    ], ids=["empty", "duplicate", "out_of_range", "negative", "float", "unknown_label",
            "ambiguous_or_unknown_label", "duplicate_label", "mixed_types", "python_bools",
            "empty_mask", "short_mask", "not_within"])
    def test_sector_selection(self, make, wide_data: dict) -> None:
        """Bad sector selections raise sector selection."""
        with pytest.raises(CalibrationError, match="sector selection"):
            calibrate_static(wide_data, 1.2, [make()])

    def test_sector_selection_ambiguous_label(self, minimal_data_dict: dict) -> None:
        """A label matching more than one sector raises sector selection."""
        d = copy.deepcopy(minimal_data_dict)
        d["sector_labels"] = ["A", "A", "C"]
        with pytest.raises(CalibrationError, match="sector selection"):
            calibrate_static(d, 1.2, [VAShareTarget(["A"], factor=1.05)])

    @pytest.mark.parametrize("make", [
        lambda: VAShareTarget([5, 6], factor=1.1),
        lambda: OutputTarget([0], share=0.5, within=[0, 6]),
    ], ids=["va_share", "output_share"])
    def test_single_region(self, make, wide_data: dict) -> None:
        """A share group or parent spanning regions raises single region."""
        with pytest.raises(CalibrationError, match="single region"):
            calibrate_static(wide_data, 1.2, [make()])

    @pytest.mark.parametrize("make", [
        lambda: VAShareTarget([0]),
        lambda: VAShareTarget([0], factor=1.1, share=0.2),
        lambda: OutputTarget([0]),
        lambda: OutputTarget([0], share=0.5),
        lambda: OutputTarget([0], factor=1.1, share=0.5, within=[0, 1]),
        lambda: FinalDemandTarget("government", "R0"),
        lambda: FinalDemandTarget("government", "R0", factor=1.1, ratio=0.2),
    ], ids=["va_neither", "va_both", "output_neither", "share_without_within", "output_both",
            "fd_neither", "fd_both"])
    def test_exactly_one_of(self, make, wide_data: dict) -> None:
        """Both, neither, or share without within raises exactly one of."""
        with pytest.raises(CalibrationError, match="exactly one of"):
            calibrate_static(wide_data, 1.2, [make()])

    @pytest.mark.parametrize("make", [
        lambda: VAShareTarget([0], factor=0.0),
        lambda: VAShareTarget([0], factor=-1.1),
        lambda: VAShareTarget([0], factor=np.nan),
        lambda: VAShareTarget([0], factor=np.inf),
        lambda: OutputTarget([2], factor=0.0),
        lambda: OutputTarget([0], factor=-0.5, within=[0, 1]),
        lambda: FinalDemandTarget("government", "R0", factor=-1.0),
    ], ids=["va_zero", "va_negative", "va_nan", "va_inf", "output_zero", "within_negative", "fd_negative"])
    def test_target_factor(self, make, wide_data: dict) -> None:
        """A factor that is not finite and positive raises target factor."""
        with pytest.raises(CalibrationError, match="target factor"):
            calibrate_static(wide_data, 1.2, [make()])

    @pytest.mark.parametrize("make", [
        lambda: VAShareTarget([0], share=0.0),
        lambda: VAShareTarget([0], share=1.0),
        lambda: VAShareTarget([0], share=1.5),
        lambda: VAShareTarget([0], share=-0.1),
        lambda: VAShareTarget([0], factor=7.0),
        lambda: OutputTarget([0], share=1.0, within=[0, 1]),
        lambda: FinalDemandTarget("government", "R0", ratio=0.0),
        lambda: FinalDemandTarget("government", "R0", ratio=-0.1),
    ], ids=["zero", "one", "above_one", "negative", "factor_above_one", "output_one",
            "ratio_zero", "ratio_negative"])
    def test_target_share(self, make, wide_data: dict) -> None:
        """A resolved share or ratio outside (0, 1) raises target share."""
        with pytest.raises(CalibrationError, match="target share"):
            calibrate_static(wide_data, 1.2, [make()])

    def test_base_value(self, inactive_sector_data_dict: dict) -> None:
        """An output factor on a group with zero base output raises base value."""
        with pytest.raises(CalibrationError, match="base value"):
            calibrate_static(inactive_sector_data_dict, 1.2, [OutputTarget([3], factor=1.2)])

    @pytest.mark.parametrize("make", [
        lambda: FinalDemandTarget("consumption", "R0", factor=1.1),
        lambda: FinalDemandTarget("inventories", "R0", factor=1.1),
        lambda: FinalDemandTarget("imports", "R0", factor=1.1),
        lambda: FinalDemandTarget("government", "R9", factor=1.1),
    ], ids=["consumption", "inventories", "imports", "region"])
    def test_unknown_category_or_region(self, make, wide_data: dict) -> None:
        """Unknown categories (including consumption and inventories) and regions raise unknown."""
        with pytest.raises(CalibrationError, match="unknown"):
            calibrate_static(wide_data, 1.2, [make()])

    def test_unknown_closure(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """An unknown value_added_closure raises unknown."""
        with pytest.raises(CalibrationError, match="unknown"):
            calibrate_static(wide_data, 1.2, new_A=_wide_new_A(wide_base), value_added_closure="wages")

    @pytest.mark.parametrize("options", [
        {"max_scale_factor": 1.0},
        {"max_scale_factor": 0.5},
        {"max_technology_factor": 1.0, "solve_technology": True},
        {"tol": 0.0},
        {"tol": -1e-12},
        {"tol": 1e-8},
        {"max_iter": 0},
    ], ids=["scale_one", "scale_half", "technology_one", "tol_zero", "tol_negative", "tol_large", "max_iter_zero"])
    def test_invalid_option(self, options: dict, wide_data: dict) -> None:
        """Bounds <= 1, tol outside (0, 1e-9] or max_iter < 1 raise invalid option."""
        with pytest.raises(CalibrationError, match="invalid option"):
            calibrate_static(wide_data, 1.2, **options)

    @pytest.mark.parametrize("targets", [
        [VAShareTarget([0, 1], factor=1.05), VAShareTarget([0, 1], factor=1.05)],
        [VAShareTarget([0, 1], factor=1.05), VAShareTarget([0, 1], factor=1.06)],
    ], ids=["redundant", "contradictory"])
    def test_linearly_dependent(self, targets, wide_data: dict) -> None:
        """Redundant or contradictory targets raise linearly dependent."""
        with pytest.raises(CalibrationError, match="linearly dependent"):
            calibrate_static(wide_data, CASE_B, targets)

    def test_no_table_within(self, wide_data: dict) -> None:
        """Case F at bound 3 raises no table within."""
        with pytest.raises(CalibrationError, match="no table within"):
            calibrate_static(wide_data, {"R0": 1.0, "R1": 3.0}, max_scale_factor=3.0)

    def test_not_reachable(self, wide_data: dict) -> None:
        """Case H without bounds raises not reachable."""
        with pytest.raises(CalibrationError, match="not reachable"):
            calibrate_static(wide_data, 1.0, [VAShareTarget([0], factor=6.0)],
                             max_scale_factor=None, max_technology_factor=None)

    def test_verification_failed(self, wide_data: dict) -> None:
        """_verify passes on a rebuilt table and raises verification failed once it is corrupted."""
        acc, tech, resolved, op, h, w, L, _ = _white_box_fixed(wide_data, CASE_B, _case_c_targets())
        s, _, _ = _solve_scales(op, h, w, L, tol=1e-10, max_iter=100)
        new_data, x_new = _rebuild_fixed(acc, tech, resolved, s)
        np.testing.assert_allclose(_model(new_data).x0, x_new, rtol=1e-10)
        _verify(new_data, acc, tech, resolved)
        bad = copy.deepcopy(new_data)
        bad["gov_vec"] = bad["gov_vec"] * 1.01
        with pytest.raises(CalibrationError, match="verification failed"):
            _verify(bad, acc, tech, resolved)

    def test_verification_flows(self, wide_data: dict) -> None:
        """The solved-mode rebuild passes _verify and is corrupted the same way."""
        acc, tech, resolved, op, h, w, L, _ = _white_box_flows(wide_data, CASE_B, _case_c_targets())
        s, _, _ = _solve_scales(op, h, w, L, tol=1e-10, max_iter=100)
        new_data, x_new = _rebuild_flows(acc, tech, resolved, s)
        np.testing.assert_allclose(_model(new_data).x0, x_new, rtol=1e-10)
        _verify(new_data, acc, tech, resolved)
        bad = copy.deepcopy(new_data)
        bad["Z0"] = bad["Z0"] * 1.001
        with pytest.raises(CalibrationError, match="verification failed"):
            _verify(bad, acc, tech, resolved)


# Accounting
class TestAccounting:
    """The rebuilt table keeps the accounting structure of the input."""

    def test_identities(self, case_c_fixed, case_c_solved) -> None:
        """Row and column identities hold to 1e-9 in both modes."""
        _assert_identities(case_c_fixed.data)
        _assert_identities(case_c_solved.data)

    @pytest.mark.parametrize("solve_technology", MODES)
    @pytest.mark.parametrize("layout", ["N", "N1", "NR"])
    def test_shapes_kept(self, layout: str, solve_technology: bool) -> None:
        """Final-demand arrays keep their (N,), (N, 1) or (N, R) shape."""
        if layout == "NR":
            data, targets = _make_wide_data_dict(), [VAShareTarget([0, 1], factor=1.05)]
        else:
            data, targets = _make_data_dict(), [VAShareTarget([0], factor=0.95)]
            if layout == "N":
                for key in FD_KEYS:
                    data[key] = data[key][:, 0].copy()
        result = calibrate_static(data, 1.25, targets, solve_technology=solve_technology)
        for key in data:
            if isinstance(data[key], np.ndarray):
                assert np.shape(result.data[key]) == np.shape(data[key]), key

    def test_profits_written_when_absent(self, minimal_data_dict: dict) -> None:
        """A dict without profits0 gets profits0 equal to the loader's residual profits."""
        d = copy.deepcopy(minimal_data_dict)
        d["cap0"] = d["cap0"] + d.pop("profits0") - 0.5
        result = calibrate_static(d, 1.3)
        assert "profits0" in result.data
        np.testing.assert_allclose(result.data["profits0"], 1.3 * 0.5, rtol=1e-10)
        np.testing.assert_allclose(_model(result.data).profits0, result.data["profits0"], rtol=1e-10)

    @pytest.mark.parametrize("solved", MODES)
    def test_zeros_and_signs(self, solved: bool, case_c_fixed, case_c_solved, wide_data: dict) -> None:
        """Zero cells stay zero and the negative inventory cell stays negative."""
        result = case_c_solved if solved else case_c_fixed
        for key in FD_KEYS:
            old, new = np.asarray(wide_data[key]), np.asarray(result.data[key])
            np.testing.assert_array_equal(new[old == 0], 0.0)
            assert np.all(np.sign(new) == np.sign(old)), key
        np.testing.assert_array_equal(np.asarray(result.data["Z0"])[wide_data["Z0"] == 0], 0.0)
        assert result.data["invnt_vec"][7, 1] < 0
        np.testing.assert_array_equal(np.stack([result.data[k][4] for k in FD_KEYS]), 0.0)

    @pytest.mark.parametrize("solve_technology", MODES)
    def test_inactive_sector_stays_zero(self, solve_technology: bool, inactive_sector_data_dict: dict) -> None:
        """The inactive sector keeps zero flows, output and factor payments."""
        result = calibrate_static(
            inactive_sector_data_dict, 1.3, [VAShareTarget([0], factor=0.95)], solve_technology=solve_technology
        )
        d = result.data
        np.testing.assert_array_equal(d["Z0"][3, :], 0.0)
        np.testing.assert_array_equal(d["Z0"][:, 3], 0.0)
        for key in FD_KEYS:
            np.testing.assert_array_equal(np.asarray(d[key])[3], 0.0)
        for key in ("l0", "cap0", "tax0", "imp0", "profits0"):
            assert d[key][3] == 0.0, key
        np.testing.assert_array_equal(result.A[3, :], 0.0)
        np.testing.assert_array_equal(result.A[:, 3], 0.0)

    @pytest.mark.parametrize("solve_technology", MODES)
    def test_l0_by_skill(self, solve_technology: bool, skill_data_dict: dict) -> None:
        """l0_by_skill columns sum to the new l0."""
        result = calibrate_static(
            skill_data_dict, 1.2, [VAShareTarget([0], factor=1.05)], solve_technology=solve_technology
        )
        sk = np.asarray(result.data["l0_by_skill"])
        assert sk.shape == skill_data_dict["l0_by_skill"].shape
        np.testing.assert_allclose(sk.sum(axis=0), result.data["l0"], rtol=1e-10)

    def test_unknown_key_copied(self, wide_data: dict) -> None:
        """A key the calibration does not know is copied unchanged."""
        d = copy.deepcopy(wide_data)
        d["my_note"] = {"source": "test", "values": [1, 2, 3]}
        result = calibrate_static(d, CASE_B, _case_c_targets())
        assert result.data["my_note"] == d["my_note"]

    def test_region_keys_from_config(self, wide_data: dict) -> None:
        """region_map and region_labels are written when they came from config."""
        d = _no_region_keys(wide_data)
        result = calibrate_static(d, CASE_B, config=_wide_region_config())
        assert set(result.data) == set(d) | {"profits0", "region_map", "region_labels"}
        np.testing.assert_array_equal(result.data["region_map"], wide_data["region_map"])
        assert list(result.data["region_labels"]) == ["R0", "R1"]


# Config
class TestConfig:
    """The caller's config defines regions and household parameters."""

    def test_regions_through_config(self, wide_data: dict, case_c_fixed, tmp_path: Path) -> None:
        """Regions from config give the same table as region_map in the dict, also after reload."""
        result = calibrate_static(_no_region_keys(wide_data), CASE_B, _case_c_targets(),
                                  config=_wide_region_config())
        _assert_flows_close(case_c_fixed.data, result.data, rtol=1e-10)
        path = tmp_path / "regions.pkl"
        result.save(path)
        m = InputOutputModel(
            n_periods=2, time_frequency="quarterly",
            config=ModelConfig(n_periods=2, time_frequency="quarterly", prod_function="leontief",
                               data_path=str(path)),
        )
        assert m.n_regions == 2
        assert list(m.region_labels) == ["R0", "R1"]
        np.testing.assert_allclose(_gdp(m), case_c_fixed.gdp_calibrated, rtol=1e-8)

    def test_c_other_coef_changes_diagnostics_only(self, wide_data: dict) -> None:
        """c_other_coef=0.3 changes the wedge diagnostics, not the table."""
        a = calibrate_static(wide_data, CASE_B, _case_c_targets())
        b = calibrate_static(wide_data, CASE_B, _case_c_targets(), config=ModelConfig(c_other_coef=0.3))
        _assert_flows_close(a.data, b.data, rtol=1e-10)
        wa = np.asarray(a.diagnostics["household"]["income_wedge_base"])
        wb = np.asarray(b.diagnostics["household"]["income_wedge_base"])
        np.testing.assert_allclose(wa, 0.0, atol=1e-12)
        assert np.all(wb > 0)


# Save and load
class TestSaveLoad:
    """result.save writes a pickle the model loads through data_path."""

    def test_save_roundtrip(self, case_c_fixed, tmp_path: Path) -> None:
        """The saved pickle equals result.data and loads with the calibrated GDP."""
        path = tmp_path / "calibrated.pkl"
        case_c_fixed.save(path)
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        _assert_data_equal(loaded, case_c_fixed.data)
        m = InputOutputModel(
            n_periods=2, time_frequency="quarterly",
            config=ModelConfig(n_periods=2, time_frequency="quarterly", prod_function="leontief",
                               data_path=str(path)),
        )
        np.testing.assert_allclose(_gdp(m), case_c_fixed.gdp_calibrated, rtol=1e-8)

    @pytest.mark.parametrize("as_str", [False, True])
    def test_data_as_path(self, as_str: bool, wide_data: dict, case_c_fixed, tmp_path: Path) -> None:
        """Passing a pickle path gives the same table as passing the dict."""
        path = tmp_path / "base.pkl"
        with open(path, "wb") as f:
            pickle.dump(wide_data, f)
        result = calibrate_static(str(path) if as_str else path, CASE_B, _case_c_targets())
        _assert_flows_close(case_c_fixed.data, result.data, rtol=1e-10)


# Path
class TestPath:
    """calibrate_path chains target years, each relative to the previous table."""

    def test_two_steps(self, wide_data: dict, wide_base: InputOutputModel) -> None:
        """Two steps of g = 1.2 with share x1.05 compound to 1.44 and 1.1025."""
        step = {"gdp_factor": 1.2, "targets": [VAShareTarget([0, 1], factor=1.05)]}
        results = calibrate_path(wide_data, [step, step])
        assert len(results) == 2
        assert all(isinstance(r, StaticCalibrationResult) for r in results)
        final = _model(results[-1].data)
        np.testing.assert_allclose(_gdp(final), 1.44 * _gdp(wide_base), rtol=1e-8)
        np.testing.assert_allclose(_va_share(final, [0, 1]), 1.1025 * _va_share(wide_base, [0, 1]), rtol=1e-8)

        first = calibrate_static(wide_data, 1.2, [VAShareTarget([0, 1], factor=1.05)])
        second = calibrate_static(first.data, 1.2, [VAShareTarget([0, 1], factor=1.05)])
        _assert_flows_close(first.data, results[0].data, rtol=1e-10)
        _assert_flows_close(second.data, results[1].data, rtol=1e-10)

    def test_infeasible_step_named(self, wide_data: dict) -> None:
        """An infeasible second step raises an error naming step 1."""
        steps = [{"gdp_factor": 1.2}, {"gdp_factor": 1.0, "targets": [VAShareTarget([0], share=0.6)]}]
        with pytest.raises(CalibrationError, match="step 1"):
            calibrate_path(wide_data, steps)


# Example data
def _load_pickle(path: Path) -> dict:
    """Return the data dict stored in a pickle."""
    with open(path, "rb") as f:
        return pickle.load(f)


requires_example_1r = pytest.mark.skipif(not EXAMPLE_1R.exists(), reason="example_data.pkl not present")
requires_example_2r = pytest.mark.skipif(not EXAMPLE_2R.exists(), reason="example_data_2region.pkl not present")


class TestExampleData:
    """148-sector example tables (skipped when the pickles are absent)."""

    @requires_example_1r
    def test_uniform_growth(self) -> None:
        """Single region, g = 3: zero iterations, GDP x3, loader accepts."""
        example = _load_pickle(EXAMPLE_1R)
        base = _model(example)
        result = calibrate_static(example, 3.0, check_stationarity=False)
        assert result.diagnostics["iterations"] == 0
        _assert_gdp(_model(result.data), base, 3.0)

    @requires_example_1r
    @pytest.mark.parametrize("solve_technology", MODES)
    def test_small_sector_share(self, solve_technology: bool) -> None:
        """Single region, g = 3 with a small sector's share x0.5 by index: targets hit to 1e-8."""
        example = _load_pickle(EXAMPLE_1R)
        base = _model(example)
        va = _va(base)
        positive = np.argsort(va)[np.sort(va) > 0]
        idx = int(positive[len(positive) // 10])
        result = calibrate_static(example, 3.0, [VAShareTarget([idx], factor=0.5)],
                                  solve_technology=solve_technology, check_stationarity=False)
        new = _model(result.data)
        _assert_gdp(new, base, 3.0)
        np.testing.assert_allclose(_va_share(new, [idx]), 0.5 * _va_share(base, [idx]), rtol=1e-8)
        _assert_household(new, base)

    @requires_example_1r
    def test_new_A_two_rows(self) -> None:
        """Single region, new_A with two rows edited, g = 1.5: targets hit, result.A is new_A."""
        example = _load_pickle(EXAMPLE_1R)
        base = _model(example)
        new_A = base.A.copy()
        rows = np.argsort(new_A.sum(axis=1))[-2:]
        new_A[rows] *= 0.9
        result = calibrate_static(example, 1.5, new_A=new_A, check_stationarity=False)
        _assert_gdp(_model(result.data), base, 1.5)
        np.testing.assert_allclose(result.A, new_A, rtol=1e-10, atol=1e-15)

    @requires_example_2r
    @pytest.mark.parametrize("factors", [(3.0, 1.0), (1.0, 3.0)])
    def test_regional_growth(self, factors) -> None:
        """Two regions, g = (3, 1) and (1, 3): GDP targets hit to 1e-8 and the loader accepts."""
        example = _load_pickle(EXAMPLE_2R)
        base = _model(example)
        g = dict(zip(base.region_labels, factors))
        result = calibrate_static(example, g, check_stationarity=False)
        new = _model(result.data)
        _assert_gdp(new, base, g)
        _assert_household(new, base)


# Edge cases
def _wide_with_destocking() -> dict:
    """Return the wide fixture with a large negative inventory cell in sector 8, rebalanced."""
    d = _make_wide_data_dict()
    d["invnt_vec"][8, 0] = -27.66
    x = d["Z0"].sum(axis=1) + sum(d[key].sum(axis=1) for key in FD_KEYS)
    d["profits0"] = x - d["Z0"].sum(axis=0) - d["imp0"] - d["l0"] - d["cap0"] - d["tax0"]
    return d


def _wide_thin_margin(value_added: float) -> tuple:
    """Return the wide fixture with small value added in sector 2, and a new_A saving input 0."""
    d = _make_wide_data_dict()
    x = d["Z0"].sum(axis=1) + sum(d[key].sum(axis=1) for key in FD_KEYS)
    d["imp0"][2] = x[2] - d["Z0"][:, 2].sum() - value_added
    d["profits0"][2] = value_added - (d["l0"][2] + d["cap0"][2] + d["tax0"][2])
    new_A = d["Z0"] / x[np.newaxis, :]
    new_A[0, 2] *= 0.9
    return d, new_A


def _wide_with_entry(key: str, index: tuple, value: float) -> dict:
    """Return the wide fixture with one entry replaced and the table rebalanced through profits."""
    d = _make_wide_data_dict()
    d[key][index] = value
    x = d["Z0"].sum(axis=1) + sum(d[k].sum(axis=1) for k in FD_KEYS)
    d["profits0"] = x - d["Z0"].sum(axis=0) - d["imp0"] - d["l0"] - d["cap0"] - d["tax0"]
    return d


NEGATIVE_REJECTED = [
    ("cons_vec", (2, 0), "household consumption (sector 'R0:s2', buyer 'R0': -3)"),
    ("gov_vec", (2, 0), "government (sector 'R0:s2', buyer 'R0': -3)"),
    ("exp_vec", (2, 1), "exports (sector 'R0:s2', buyer 'R1': -3)"),
    ("Z0", (1, 2), "intermediate flows (from 'R0:s1' to 'R0:s2': -3)"),
    ("l0", (2,), "wages (sector 'R0:s2': -3)"),
    ("cap0", (2,), "capital (sector 'R0:s2': -3)"),
    ("imp0", (2,), "imports (sector 'R0:s2': -3)"),
]
NEGATIVE_ACCEPTED = [("invnt_vec", (2, 0)), ("inv_vec", (2, 0)), ("tax0", (2,))]


class TestEdgeCases:
    """Edge cases: negative output, implied conditions, thin margins and argument types."""

    def test_negative_output_is_named_and_can_be_pinned(self) -> None:
        """A destocking cell that drives output below zero is reported; an output target helps."""
        data = _wide_with_destocking()
        target = OutputTarget([2], factor=0.3105)
        with pytest.raises(CalibrationError, match="verification failed: negative gross output.*OutputTarget"):
            calibrate_static(data, 1.1176, [target], check_stationarity=False)
        result = calibrate_static(data, 1.1176, [target, OutputTarget([8], factor=1.1176)],
                                  check_stationarity=False)
        assert result.output_factor.min() > 0.0
        np.testing.assert_allclose(result.output_factor[[2, 8]], [0.3105, 1.1176], rtol=1e-8)
        _assert_identities(result.data)

    @pytest.mark.parametrize("solve_technology", MODES)
    def test_closed_economy_with_output_target(self, solve_technology: bool) -> None:
        """A household row implied by the identities is dropped in both modes, and still holds."""
        data = _closed_economy()
        base = _model(data)
        result = calibrate_static(data, 1.5, [OutputTarget([0], factor=1.6)],
                                  solve_technology=solve_technology, check_stationarity=False)
        assert result.diagnostics["dropped_rows"] == ["household:Region0"]
        new = _model(result.data)
        np.testing.assert_allclose(result.output_factor[0], 1.6, rtol=1e-8)
        _assert_gdp(new, base, 1.5)
        _assert_household(new, base)

    def test_household_row_kept_on_open_economy(self, wide_data: dict) -> None:
        """On an ordinary table the household rows are not dropped in solved mode."""
        result = calibrate_static(wide_data, CASE_B, solve_technology=True, check_stationarity=False)
        assert result.diagnostics["dropped_rows"] == []
        assert result.diagnostics["household"]["ratio_constrained"].all()

    def test_proportional_closure_warns_on_thin_margin(self) -> None:
        """Value added at 0.5% of output: proportional closure warns, profits keeps wages."""
        data, new_A = _wide_thin_margin(0.005 * 89.2)
        prop = calibrate_static(data, 1.0, new_A=new_A, check_stationarity=False)
        assert any("proportional" in msg for msg in prop.diagnostics["warnings"])
        prof = calibrate_static(data, 1.0, new_A=new_A, value_added_closure="profits",
                                check_stationarity=False)
        assert not any("proportional" in msg for msg in prof.diagnostics["warnings"])
        np.testing.assert_allclose(prof.data["l0"][2] / prof.output_factor[2], data["l0"][2], rtol=1e-8)

    def test_proportional_closure_falls_back_at_zero_margin(self) -> None:
        """Value added at rounding level: profits take the change, wages per unit are kept."""
        data, new_A = _wide_thin_margin(1e-9)
        result = calibrate_static(data, 1.0, new_A=new_A, check_stationarity=False)
        np.testing.assert_allclose(result.data["l0"][2] / result.output_factor[2], data["l0"][2], rtol=1e-8)
        _assert_identities(result.data)

    def test_default_region_labels_not_written(self) -> None:
        """Labels the loader invented are not written, so labels from a later config still apply."""
        result = calibrate_static(_make_two_region_data_dict(), 1.2, check_stationarity=False)
        assert "region_labels" not in result.data
        assert _model(result.data, region_labels=["DE", "FR"]).region_labels == ["DE", "FR"]

    def test_target_entries_carry_index_and_row(self, wide_data: dict) -> None:
        """Each diagnostics entry names its input target; rows added by an option have none."""
        targets = [FinalDemandTarget("investment", factor=1.05), VAShareTarget([0, 1], factor=1.02)]
        result = calibrate_static(wide_data, 1.2, targets, hold_final_demand_ratios=True,
                                  check_stationarity=False)
        entries = result.diagnostics["targets"]
        assert [e["index"] for e in entries] == [0, 0, 1, None, None, None, None]
        assert entries[0]["row"] == "final_demand:investment:R0"
        assert entries[3]["row"] == "final_demand:government:R0"

    def test_awkward_argument_types(self, wide_data: dict) -> None:
        """A 0-d array, non-sequence targets and missing steps raise CalibrationError."""
        with pytest.raises(CalibrationError, match="sector selection"):
            calibrate_static(wide_data, 1.2, [VAShareTarget(np.array(1), factor=1.1)])
        with pytest.raises(CalibrationError, match="unknown"):
            calibrate_static(wide_data, 1.2, 5)
        with pytest.raises(CalibrationError, match="invalid option"):
            calibrate_path(wide_data, None)
        result = calibrate_static(wide_data, 1.2, None, check_stationarity=False)
        assert result.diagnostics["iterations"] == 0

    @pytest.mark.parametrize("key, index, where", NEGATIVE_REJECTED, ids=[c[0] for c in NEGATIVE_REJECTED])
    @pytest.mark.parametrize("solve_technology", MODES)
    def test_negative_entry_rejected(self, key, index, where, solve_technology: bool) -> None:
        """A negative entry in an account that cannot be negative is rejected and located."""
        data = _wide_with_entry(key, index, -3.0)
        with pytest.raises(CalibrationError, match=re.escape(f"negative entry in {where}")):
            calibrate_static(data, 1.3, solve_technology=solve_technology)

    def test_most_negative_entry_is_reported(self) -> None:
        """Of several negative entries in one account the most negative one is reported."""
        data = _wide_with_entry("exp_vec", (2, 1), -1.0)
        data["profits0"][9] += -5.0 - data["exp_vec"][9, 0]
        data["exp_vec"][9, 0] = -5.0
        with pytest.raises(CalibrationError, match=re.escape("exports (sector 'R1:s3', buyer 'R0': -5)")):
            calibrate_static(data, 1.3)

    def test_negative_import_of_idle_sector_rejected(self) -> None:
        """A negative import entry is rejected also in a sector with zero output."""
        data = _make_inactive_sector_data_dict()
        data["imp0"] = np.array(data["imp0"], dtype=np.float64)
        data["profits0"] = np.array(data["profits0"], dtype=np.float64)
        data["imp0"][3] = -3.0
        data["profits0"][3] += 3.0
        with pytest.raises(CalibrationError, match=re.escape("negative entry in imports (sector 'D': -3)")):
            calibrate_static(data, 1.2)

    def test_rounding_negative_accepted(self) -> None:
        """A negative entry at rounding level is not rejected."""
        data = _wide_with_entry("cons_vec", (2, 0), -1e-12)
        result = calibrate_static(data, 1.3, check_stationarity=False)
        assert result.diagnostics["iterations"] == 0

    @pytest.mark.parametrize("key, index", NEGATIVE_ACCEPTED, ids=[c[0] for c in NEGATIVE_ACCEPTED])
    def test_negative_entry_accepted(self, key, index) -> None:
        """Negative inventory, investment and tax entries are accepted and keep their sign."""
        data = _wide_with_entry(key, index, -3.0)
        result = calibrate_static(data, CASE_B, _case_c_targets(), check_stationarity=False)
        assert result.data[key][index] < 0.0
        _assert_identities(result.data)

    def test_negative_profits_accepted(self) -> None:
        """A loss-making sector (negative profits) is accepted."""
        data = _make_wide_data_dict()
        shift = data["profits0"][2] + 1.0
        data["profits0"][2] -= shift
        data["imp0"][2] += shift
        result = calibrate_static(data, 1.3, check_stationarity=False)
        assert result.data["profits0"][2] < 0.0
