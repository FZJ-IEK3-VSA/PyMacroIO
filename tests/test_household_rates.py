"""Tests for household accounts under household_rate_mode, Monte Carlo draws and unit invariance."""

from __future__ import annotations

import numpy as np
import pytest

from pyMacroIO.model import InputOutputModel
from pyMacroIO.config import ModelConfig
from pyMacroIO.uncertainty import MonteCarloUncertaintyAnalysis

from conftest import (
    _make_data_dict,
    _make_two_region_data_dict,
    _make_bilateral_data_dict,
    _make_wide_data_dict,
    _make_row_data_dict,
    _make_skill_data_dict,
)

FIXTURES = {
    "minimal":    _make_data_dict,
    "two_region": _make_two_region_data_dict,
    "bilateral":  _make_bilateral_data_dict,
    "wide":       _make_wide_data_dict,
    "row":        _make_row_data_dict,
    "skill":      _make_skill_data_dict,
}


def _model(data: dict, n_periods: int = 20, **kwargs) -> InputOutputModel:
    """Return an InputOutputModel on data with the given ModelConfig options."""
    config = ModelConfig(n_periods=n_periods, time_frequency="quarterly", **kwargs)
    return InputOutputModel(
        n_periods=n_periods, time_frequency="quarterly", config=config, _data_dict=data,
    )


def _drift(result: dict) -> float:
    """Return max_t |gdp_t / gdp_0 - 1|."""
    gdp = result["gdp"]
    return float(np.max(np.abs(gdp / gdp[0] - 1.0)))


# Base-year identities in benchmark mode
RATE_SETTINGS = [
    {},
    {"income_tax_rate": 0.2, "savings_rate": 0.1, "c_other_coef": 0.2},
    {"savings_rate": 0.02},                              # W < 0 on two_region, bilateral, wide
    {"income_tax_rate": [0.0, 0.25], "savings_rate": 0.15},
    {"c_other_coef": 0.3},
]


def _rate_kwargs(fixture: str, settings: dict) -> dict:
    """Use a scalar tax rate on single-region fixtures."""
    kw = dict(settings)
    if isinstance(kw.get("income_tax_rate"), list) and FIXTURES[fixture]().get("region_map") is None:
        kw["income_tax_rate"] = kw["income_tax_rate"][-1]
    return kw


class TestBenchmarkIdentities:
    """Household accounts per region: C, tax, disposable income and savings."""

    @pytest.mark.parametrize("settings", RATE_SETTINGS,
                             ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()) or "default")
    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide"])
    def test_household_identities(self, fixture: str, settings: dict) -> None:
        """Base year replicated with the user's rates; tax and savings identities hold."""
        m = _model(FIXTURES[fixture](), n_periods=15, **_rate_kwargs(fixture, settings))
        m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        res = m.run_model(validate=True)

        tau = m.income_tax_rate_r
        s = m.savings_rate_r
        nu = m.c_other_coef_r
        w = m._baseline_income_wedge_r
        y = res["household_income_regional"]
        c = res["consumption_by_hh_region"]
        tax = res["income_tax_regional"]
        disp = res["disposable_income_regional"]
        sav = res["savings_regional"]
        scale = float(np.max(np.abs(y)))
        tol = dict(rtol=1e-12, atol=1e-12 * scale)

        # Base year.
        np.testing.assert_allclose(m.base_household_income_r, y[:, 0] + w, **tol)
        np.testing.assert_allclose(c[:, 0], (1 - nu) * (1 - s) * (1 - tau) * (y[:, 0] + w), **tol)
        np.testing.assert_allclose(sav[:, 0], s * disp[:, 0], **tol)
        if "savings_rate" in settings:
            np.testing.assert_allclose(s, settings["savings_rate"], rtol=1e-15)

        # Every period of the shocked run.
        np.testing.assert_allclose(tax, tau[:, None] * (y + w[:, None]), **tol)
        np.testing.assert_allclose(disp, y + w[:, None] - tax, **tol)
        np.testing.assert_allclose(sav, disp - c / (1 - nu[:, None]), **tol)
        assert np.min(c / c[:, [0]]) < 0.75

        # Additivity of the regional arrays.
        np.testing.assert_allclose(res["savings"], sav.sum(axis=0), **tol)
        np.testing.assert_allclose(res["gdp"], res["gdp_regional"].sum(axis=0), rtol=1e-12)
        np.testing.assert_allclose(c.sum(axis=0), res["realised_consumption"].sum(axis=0), rtol=1e-12)

    @pytest.mark.parametrize("fixture", ["two_region", "bilateral", "wide"])
    def test_negative_autonomous_income(self, fixture: str) -> None:
        """savings_rate=0.02 needs W < 0 in some region, and the base year is still replicated."""
        m = _model(FIXTURES[fixture](), n_periods=60, savings_rate=0.02)
        assert np.any(m._baseline_income_wedge_r < 0)
        res = m.run_model(validate=True)
        assert _drift(res) <= 1e-12
        np.testing.assert_allclose(res["savings_regional"][:, 0],
                                   0.02 * res["disposable_income_regional"][:, 0], rtol=1e-12)


# Shift mode
class TestShiftMode:
    """In "shift" mode the configured rates apply from period 1."""

    @pytest.mark.parametrize("settings", [
        {"income_tax_rate": 0.1},
        {"savings_rate": 0.2},
        {"savings_rate": 0.02, "income_tax_rate": 0.1},
    ], ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()))
    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide", "row"])
    def test_unshocked_run_drifts(self, fixture: str, settings: dict) -> None:
        """Explicit rates move an unshocked shift-mode run (> 1e-3); benchmark stays flat."""
        shift = _model(FIXTURES[fixture](), n_periods=40, household_rate_mode="shift", **settings)
        bench = _model(FIXTURES[fixture](), n_periods=40, **settings)
        assert _drift(shift.run_model(validate=True)) > 1e-3
        assert _drift(bench.run_model(validate=True)) <= 1e-12

    @pytest.mark.parametrize("closure", [
        {},
        {"investment_closure": "savings_driven", "gov_income_elasticity": 0.5},
        {"investment_closure": "accelerator", "household_closure_mode": "scarred"},
    ], ids=["fixed", "savings_driven", "accelerator"])
    @pytest.mark.parametrize("fixture", list(FIXTURES))
    def test_default_rates_shift_equals_benchmark(self, fixture: str, closure: dict) -> None:
        """With default rates shift and benchmark give identical result arrays under a shock."""
        res = []
        for mode in ("shift", "benchmark"):
            m = _model(FIXTURES[fixture](), n_periods=25, household_rate_mode=mode, **closure)
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
            res.append(m.run_model())
        arrays = [k for k, v in res[1].items() if isinstance(v, np.ndarray)]
        assert "income_tax_regional" in arrays
        for key in arrays:
            np.testing.assert_array_equal(res[0][key], res[1][key], err_msg=key)


# Marginal propensities
class TestMarginalPropensities:
    """In benchmark mode the tax and savings rates set the response to income changes."""

    @staticmethod
    def _consumption_fall(fixture: str, **kwargs) -> float:
        m = _model(FIXTURES[fixture](), n_periods=12, household_closure_mode="scarred", **kwargs)
        m.output_constraint_[:, 3:6] = 0.7 * m.x0[:, None]
        res = m.run_model(validate=True)
        c = res["consumption_by_hh_region"].sum(axis=0)
        return 1.0 - float(np.min(c)) / float(c[0])

    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide", "row"])
    def test_higher_tax_smaller_consumption_fall(self, fixture: str) -> None:
        """(s 0.1, tax 0.3) gives a smaller consumption fall than (s 0.1, tax 0)."""
        taxed = self._consumption_fall(fixture, savings_rate=0.1, income_tax_rate=0.3)
        untaxed = self._consumption_fall(fixture, savings_rate=0.1, income_tax_rate=0.0)
        assert 0.0 < taxed < untaxed - 0.01

    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide", "row"])
    def test_higher_savings_rate_smaller_consumption_fall(self, fixture: str) -> None:
        """savings_rate 0.3 gives a smaller consumption fall than savings_rate 0.05."""
        high = self._consumption_fall(fixture, savings_rate=0.3)
        low = self._consumption_fall(fixture, savings_rate=0.05)
        assert 0.0 < high < low - 0.01


# Monte Carlo
class TestMonteCarloDraws:
    """A savings-rate draw patched as uncertainty.py does keeps the benchmark baseline flat."""

    @pytest.mark.parametrize("draw", [0.01, 0.25])
    @pytest.mark.parametrize("settings", [
        {},
        {"income_tax_rate": 0.1},
        {"investment_closure": "savings_driven", "income_tax_rate": 0.1, "gov_revenue_recycling": 0.5},
    ], ids=["default", "tax", "savings_driven"])
    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide"])
    def test_patched_savings_rate_is_flat(self, fixture: str, settings: dict, draw: float) -> None:
        """After a savings-rate draw and refresh the run is flat and replicates C0."""
        m = _model(FIXTURES[fixture](), n_periods=60, **settings)
        for r in range(m.n_regions):
            m.savings_rate_r[r] = m._validate_savings_rate_value(draw)
            m._refresh_household_scalars_r(r)
        res = m.run_model(validate=True)
        assert _drift(res) <= 1e-12
        np.testing.assert_allclose(res["savings_regional"][:, 0],
                                   draw * res["disposable_income_regional"][:, 0],
                                   rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("settings", [
        {},
        {"investment_closure": "savings_driven", "income_tax_rate": 0.1},
    ], ids=["default", "savings_driven_tax"])
    def test_baseline_uncertainty_paths_are_flat(self, settings: dict, capsys) -> None:
        """run_uncertainty_analysis("baseline") with savings_rate sampled gives flat GDP paths."""
        base = _model(_make_two_region_data_dict(), n_periods=40, **settings)
        mc = MonteCarloUncertaintyAnalysis(base, n_simulations=6)
        res = mc.run_uncertainty_analysis("baseline", seed=1)
        draws = res["parameters"]["savings_rate"]
        assert draws.shape == (2, 6) and np.ptp(draws) > 0.05
        gdp = res["gdp"]
        assert np.all(np.isfinite(gdp))
        np.testing.assert_allclose(gdp, gdp[[0], :] * np.ones_like(gdp), rtol=1e-12)


# Unit invariance
def _scaled(data: dict, k: float) -> dict:
    """Return data with every flow multiplied by k."""
    out = dict(data)
    for key in ("Z0", "cons_vec", "gov_vec", "inv_vec", "invnt_vec", "exp_vec",
                "l0", "cap0", "tax0", "imp0", "profits0", "l0_by_skill"):
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float64) * k
    out["consumer_taxes_total"] = float(out["consumer_taxes_total"]) * k
    out["fd_imports_totals"] = {key: v * k for key, v in out["fd_imports_totals"].items()}
    return out


class TestUnitInvariance:
    """Relative paths do not depend on the units of the table (upstream issue 6)."""

    @pytest.mark.parametrize("settings", [
        {},
        {"income_tax_rate": 0.1, "savings_rate": 0.1, "investment_closure": "savings_driven"},
    ], ids=["default", "tax_savings_driven"])
    @pytest.mark.parametrize("hcm", ["scarred", "return_to_base"])
    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "skill"])
    def test_relative_paths_equal_across_units(self, fixture: str, hcm: str, settings: dict) -> None:
        """gdp / gdp[0] and consumption / base agree to 1e-10 at scales 1, 1e-3 and 1e-6."""
        paths = []
        for k in (1.0, 1e-3, 1e-6):
            m = _model(_scaled(FIXTURES[fixture](), k), n_periods=20,
                       household_closure_mode=hcm, **settings)
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
            res = m.run_model(validate=True)
            c = res["consumption_by_hh_region"]
            paths.append((res["gdp"] / res["gdp"][0], c / c[:, [0]]))
        assert np.min(paths[0][0]) < 0.95
        for gdp_rel, c_rel in paths[1:]:
            np.testing.assert_allclose(gdp_rel, paths[0][0], rtol=0, atol=1e-10)
            np.testing.assert_allclose(c_rel, paths[0][1], rtol=0, atol=1e-10)

    @pytest.mark.parametrize("hcm", ["scarred", "return_to_base", "frozen"])
    def test_findemand_cd_zero_base_consumption(self, hcm: str) -> None:
        """A region with zero base consumption returns (0.0, zeros)."""
        m = _model(_make_data_dict(), n_periods=5)
        theta = np.array([0.3, 0.3, 0.4])
        total, cd = m.findemand_cd(theta, 0.0, 1.0, 10.0, 0.0, base_consumption_total=0.0,
                                   household_closure_mode=hcm)
        assert total == 0.0
        np.testing.assert_array_equal(cd, np.zeros(3))


class TestPerRegionSavingsRate:
    def test_one_rate_per_region(self) -> None:
        from conftest import _make_two_region_data_dict
        from test_investment_closures import _model
        m = _model(_make_two_region_data_dict(), 40, savings_rate=[0.1, 0.25],
                   household_closure_mode="scarred")
        np.testing.assert_allclose(m.savings_rate_r, [0.1, 0.25])
        r = m.run_model(validate=True)
        np.testing.assert_allclose(r["gdp"], r["gdp"][0], rtol=1e-12)
        disposable = r["disposable_income_regional"][:, 0]
        np.testing.assert_allclose(r["savings_regional"][:, 0] / disposable, [0.1, 0.25], rtol=1e-12)

    def test_scalar_matches_repeated_list(self) -> None:
        from conftest import _make_two_region_data_dict
        from test_investment_closures import _model
        a = _model(_make_two_region_data_dict(), 12, savings_rate=0.2)
        b = _model(_make_two_region_data_dict(), 12, savings_rate=[0.2, 0.2])
        for m in (a, b):
            m.apply_consumption_shock(start=3, duration=3, intensity=0.2)
        np.testing.assert_array_equal(a.run_model()["gdp"], b.run_model()["gdp"])

    def test_wrong_length_rejected(self) -> None:
        from conftest import _make_two_region_data_dict
        from test_investment_closures import _model
        with pytest.raises(ValueError, match="one value per region"):
            _model(_make_two_region_data_dict(), 4, savings_rate=[0.1, 0.2, 0.3])
