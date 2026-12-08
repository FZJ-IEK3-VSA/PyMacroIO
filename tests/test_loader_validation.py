"""Loader validation: scale-free identities, optional x0, shapes, regions and column viability."""

from __future__ import annotations

import copy
import logging
import pickle
from pathlib import Path

import numpy as np
import pytest

from pyMacroIO.calibration import calibrate_static
from pyMacroIO.config import ModelConfig
from pyMacroIO.model import InputOutputModel

from conftest import _make_bilateral_data_dict, _make_data_dict, _make_two_region_data_dict

EXAMPLE_1R = Path(__file__).resolve().parents[1] / "data" / "example_data.pkl"
FD_KEYS = ("cons_vec", "gov_vec", "inv_vec", "invnt_vec", "exp_vec")
FLOW_KEYS = ("Z0", "l0", "cap0", "tax0", "imp0", "profits0", "l0_by_skill", "x0") + FD_KEYS


def _build(d: dict, T: int = 4, **cfg) -> InputOutputModel:
    return InputOutputModel(
        n_periods=T,
        time_frequency="quarterly",
        config=ModelConfig(n_periods=T, time_frequency="quarterly", prod_function="leontief", **cfg),
        _data_dict=d,
    )


def _scaled(d: dict, factor: float) -> dict:
    out = copy.deepcopy(d)
    for key in FLOW_KEYS:
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float64) * factor
    return out


def _residual_profits(d: dict) -> np.ndarray:
    x = np.asarray(d["Z0"]).sum(axis=1) + sum(np.asarray(d[k]).reshape(len(d["Z0"]), -1).sum(axis=1)
                                              for k in FD_KEYS)
    return x - np.asarray(d["Z0"]).sum(axis=0) - d["imp0"] - d["l0"] - d["cap0"] - d["tax0"]


class TestScaleFreeIdentities:
    @pytest.mark.skipif(not EXAMPLE_1R.exists(), reason="example_data.pkl not present")
    @pytest.mark.parametrize("factor", [2.5, 1e-6])
    @pytest.mark.parametrize("with_profits", [False, True])
    def test_example_pickle_scaled_loads(self, factor: float, with_profits: bool) -> None:
        """The example table loads with every flow scaled by 2.5 or 1e-6, with or withoutprofits."""
        with open(EXAMPLE_1R, "rb") as fh:
            d = pickle.load(fh)
        if with_profits:
            d["profits0"] = _residual_profits(d)
        model = _build(_scaled(d, factor), T=2)
        base = _build(d, T=2)
        np.testing.assert_allclose(model.x0, factor * base.x0, rtol=1e-12)
        np.testing.assert_allclose(model.A, base.A, rtol=1e-9, atol=1e-15)

    @pytest.mark.parametrize("factor", [1.0, 1e6, 1e-6])
    def test_relative_va_imbalance_rejected_at_any_scale(self, factor: float) -> None:
        """A 1% profits0 imbalance is rejected whatever the units of the table."""
        d = _make_data_dict()
        d["profits0"] = d["profits0"].copy()
        d["profits0"][0] *= 1.0 + 0.01 * 50.0 / d["profits0"][0]  # 0.5 against mean output ~50
        with pytest.raises(ValueError, match="Value added inconsistency"):
            _build(_scaled(d, factor))

    @pytest.mark.parametrize("factor", [1.0, 1e6, 1e-6])
    def test_small_relative_imbalance_accepted_at_any_scale(self, factor: float) -> None:
        """An imbalance below VA_IDENTITY_RTOL of mean output passes whatever the units."""
        d = _make_data_dict()
        d["profits0"] = d["profits0"] + np.array([1e-4, 0.0, 0.0])
        _build(_scaled(d, factor))

    def test_profits_residual_without_profits0(self) -> None:
        """Without profits0 the loader defines profits as the residual and checks nothing."""
        d = _make_data_dict()
        expected = d.pop("profits0") + np.array([100.0, -3.0, 0.0])
        d["cap0"] = d["cap0"] - np.array([100.0, -3.0, 0.0])
        np.testing.assert_allclose(_build(d).profits0, expected)


class TestOptionalX0:
    def test_consistent_x0_accepted(self) -> None:
        d = _make_data_dict()
        x0 = _build(d).x0
        d["x0"] = x0 * (1.0 + 1e-7)
        np.testing.assert_allclose(_build(d).x0, x0)

    def test_inconsistent_x0_rejected(self) -> None:
        d = _make_data_dict()
        d["x0"] = _build(d).x0 + np.array([0.0, 1.0, 0.0])
        with pytest.raises(ValueError, match="Row IO identity violation"):
            _build(d)

    def test_x0_wrong_shape_rejected(self) -> None:
        d = _make_data_dict()
        d["x0"] = np.ones(4)
        with pytest.raises(ValueError, match="x0 has shape"):
            _build(d)

    def test_calibration_rewrites_x0(self) -> None:
        """A calibrated table never carries the stale base-year x0."""
        d = _make_data_dict()
        d["x0"] = _build(d).x0.copy()
        result = calibrate_static(d, 1.3, check_stationarity=False)
        new_x = _build(result.data).x0
        np.testing.assert_allclose(result.data["x0"], new_x, rtol=1e-12)
        assert not np.allclose(result.data["x0"], d["x0"])
        assert "x0" not in result.diagnostics["unscaled_keys"]


class TestFinalDemandShapes:
    @pytest.mark.parametrize("key", FD_KEYS)
    def test_extra_column_single_region(self, key: str) -> None:
        """An (N, 2) array with no region_map raises instead of dropping a column."""
        d = _make_data_dict()
        d[key] = np.hstack([d[key], np.zeros_like(d[key])])
        with pytest.raises(ValueError, match=rf"{key} has shape \(3, 2\)"):
            _build(d)

    @pytest.mark.parametrize("key", FD_KEYS)
    def test_one_dimensional_multi_region(self, key: str) -> None:
        d = _make_two_region_data_dict()
        d[key] = d[key].sum(axis=1)
        with pytest.raises(ValueError, match=rf"{key} has shape \(3,\)"):
            _build(d)

    @pytest.mark.parametrize("ncols", [1, 3])
    def test_wrong_column_count_multi_region(self, ncols: int) -> None:
        d = _make_two_region_data_dict()
        d["gov_vec"] = np.ones((3, ncols))
        with pytest.raises(ValueError, match="gov_vec has shape"):
            _build(d)

    def test_wrong_row_count(self) -> None:
        d = _make_data_dict()
        d["exp_vec"] = np.ones(4)
        with pytest.raises(ValueError, match="exp_vec has shape"):
            _build(d)

    def test_one_dimensional_single_region_accepted(self) -> None:
        d = _make_data_dict()
        for key in FD_KEYS:
            d[key] = d[key][:, 0]
        np.testing.assert_allclose(_build(d).x0, _build(_make_data_dict()).x0)


class TestRegions:
    @pytest.mark.parametrize("region_map", [[0, 0, 1, 1], [0, 1]], ids=["long", "short"])
    def test_region_map_length(self, region_map) -> None:
        d = _make_two_region_data_dict()
        d["region_map"] = np.array(region_map, dtype=np.int32)
        with pytest.raises(ValueError, match="region_map has shape"):
            _build(d)

    @pytest.mark.parametrize("region_map", [[0, 0, 2], [1, 1, 2], [0, -1, 1]], ids=["gap", "no_zero", "negative"])
    def test_region_map_values(self, region_map) -> None:
        d = _make_two_region_data_dict()
        d["region_map"] = np.array(region_map, dtype=np.int32)
        with pytest.raises(ValueError, match="region_map values"):
            _build(d)

    def test_config_region_map_checked(self) -> None:
        d = _make_two_region_data_dict()
        del d["region_map"]
        with pytest.raises(ValueError, match="config.region_map has shape"):
            _build(d, region_map=[0, 0, 1, 1])

    @pytest.mark.parametrize("labels", [["R0"], ["R0", "R1", "R2"]], ids=["short", "long"])
    def test_region_labels_length(self, labels) -> None:
        d = _make_two_region_data_dict()
        d["region_labels"] = labels
        with pytest.raises(ValueError, match="region_labels has"):
            _build(d)

    def test_region_labels_case_insensitive_duplicates(self) -> None:
        """Labels must be unique exactly; case-only twins load but "auto" RoW detection refuses."""
        d = _make_bilateral_data_dict()
        R = int(np.max(d["region_map"])) + 1
        d["region_labels"] = ["east", "East"] + [f"R{r}" for r in range(2, R)]
        assert _build(d).region_labels[:2] == ["east", "East"]
        d["region_labels"] = ["RoW", "row"] + [f"R{r}" for r in range(2, R)]
        with pytest.raises(ValueError, match="all read as 'RoW'"):
            _build(d)
        assert _build(d, row_region="RoW").row_region_idx == 0
        assert _build(d, row_region="row").row_region_idx == 1
        with pytest.raises(ValueError, match="ambiguous"):
            _build(d, row_region="ROW")

    def test_region_labels_exact_duplicates(self) -> None:
        d = _make_bilateral_data_dict()
        R = int(np.max(d["region_map"])) + 1
        d["region_labels"] = ["R0", "R0"] + [f"R{r}" for r in range(2, R)]
        with pytest.raises(ValueError, match="region_labels must be unique"):
            _build(d)

    def test_config_region_labels_checked(self) -> None:
        d = _make_two_region_data_dict()
        with pytest.raises(ValueError, match="config.region_labels has"):
            _build(d, region_labels=["A", "B", "C"])


class TestColumnViability:
    def _singular(self) -> dict:
        """Sectors 0 and 1 trade only with each other: zero value added, I - A singular."""
        d = _make_data_dict()
        d["Z0"] = np.array([[0., 5., 0.], [5., 0., 0.], [0., 0., 0.]])
        d["l0"] = np.array([0., 0., 5.])
        for key in ("cap0", "tax0", "imp0", "profits0"):
            d[key] = np.zeros(3)
        for key in FD_KEYS:
            d[key] = np.zeros((3, 1))
        d["cons_vec"] = np.array([[0.], [0.], [5.]])
        return d

    def test_singular_closed_loop_warns_and_runs(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
            model = _build(self._singular())
        assert any("Leontief inverse" in rec.getMessage() for rec in caplog.records)
        model.run_model()

    def test_regular_table_does_not_warn(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
            _build(_make_data_dict())
        assert not any("Leontief inverse" in rec.getMessage() for rec in caplog.records)

    def test_column_sum_just_above_one_rejected(self) -> None:
        """A column sum of 1 + 5e-7 (accepted under the old 1e-6 slack) is rejected."""
        d = _make_data_dict()
        d["sector_labels"] = ["A", "B"]
        d["Z0"] = np.array([[0., 0.], [10.0 * (1.0 + 5e-7), 0.]])
        for key in FD_KEYS:
            d[key] = np.zeros((2, 1))
        d["cons_vec"] = np.array([[10.], [10.]])
        x1 = 20.0 + 5e-6
        d["l0"] = np.array([0., x1])
        for key in ("cap0", "tax0", "imp0"):
            d[key] = np.zeros(2)
        del d["profits0"]  # sector A's (negative) profit is the residual
        with pytest.raises(ValueError, match="Column viability"):
            _build(d)
