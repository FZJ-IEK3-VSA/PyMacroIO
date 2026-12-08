"""Tests for the investment and government closures."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from pyMacroIO.model import InputOutputModel
from pyMacroIO.config import ModelConfig

from conftest import (
    _make_data_dict,
    _make_two_region_data_dict,
    _make_bilateral_data_dict,
    _make_wide_data_dict,
    _make_row_data_dict,
    _make_skill_data_dict,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FIXTURES = {
    "minimal":   _make_data_dict,
    "two_region": _make_two_region_data_dict,
    "bilateral": _make_bilateral_data_dict,
    "wide":      _make_wide_data_dict,
    "row":       _make_row_data_dict,
}

CLOSURES = {
    "fixed":            {},
    "savings_driven":   {"investment_closure": "savings_driven"},
    "savings_national": {"investment_closure": "savings_driven", "investment_savings_scope": "national"},
    "accelerator":      {"investment_closure": "accelerator"},
    "gov_eta_0.5":      {"gov_income_elasticity": 0.5},
    "gov_eta_-0.3":     {"gov_income_elasticity": -0.3},
    "gov_recycling":    {"gov_revenue_recycling": 1.0, "income_tax_rate": 0.1},
}

# A household setting overrides the closure's income_tax_rate where both set it.
HOUSEHOLD = {
    "default":          {},
    "tax_0.1":          {"income_tax_rate": 0.1},
    "savings_0.2":      {"savings_rate": 0.2},
    "savings_0.02_tax": {"savings_rate": 0.02, "income_tax_rate": 0.1},
    "scarred_tax_0.15": {"household_closure_mode": "scarred", "income_tax_rate": 0.15},
    "c_other_0.3":      {"c_other_coef": 0.3, "savings_rate": 0.1},
}


def _model(data: dict, n_periods: int = 30, **kwargs) -> InputOutputModel:
    """Return an InputOutputModel on data with the given ModelConfig options."""
    config = ModelConfig(n_periods=n_periods, time_frequency="quarterly", **kwargs)
    return InputOutputModel(
        n_periods=n_periods, time_frequency="quarterly", config=config, _data_dict=data,
    )


def _drift(result: dict) -> float:
    """Return max_t |gdp_t / gdp_0 - 1|."""
    gdp = result["gdp"]
    return float(np.max(np.abs(gdp / gdp[0] - 1.0)))


def _record_demand(m: InputOutputModel) -> dict:
    """Record demanded investment and government spending per period, and whether unrationed."""
    rec: dict = {}
    original = m.allocate_deliveries

    def _wrapped(x, O, cd, fd, d, rule, t=None):
        rec[t] = {
            "investment": float(np.sum(fd["investment"])),
            "government": float(np.sum(fd["government"])),
            "unrationed": bool(np.all(x >= d)),
        }
        return original(x, O, cd, fd, d, rule, t)

    m.allocate_deliveries = _wrapped
    return rec


def _shock(m: InputOutputModel, kind: str) -> None:
    """Apply a 3-period consumption or output-constraint shock starting at t=3."""
    if kind == "consumption":
        m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
    else:
        m.output_constraint_[:, 3:6] = 0.7 * m.x0[:, None]


# Stationarity
class TestStationarityMatrix:
    """Unshocked runs stay at the base year under every closure and household setting."""

    @pytest.mark.parametrize("closure", list(CLOSURES))
    @pytest.mark.parametrize("fixture", list(FIXTURES))
    def test_unshocked_run_is_flat(self, fixture: str, closure: str) -> None:
        """max |gdp_t / gdp_0 - 1| <= 1e-9 over 120 periods for each household setting."""
        drifts = {}
        for hh_name, hh in HOUSEHOLD.items():
            m = _model(FIXTURES[fixture](), n_periods=120, **{**CLOSURES[closure], **hh})
            drifts[hh_name] = _drift(m.run_model(validate=True))
        bad = {k: v for k, v in drifts.items() if not v <= 1e-9}
        assert not bad, f"{fixture} / {closure} drifts: {bad}"

    @pytest.mark.parametrize("closure", list(CLOSURES))
    @pytest.mark.parametrize("by_skill", [[0.05, 0.1, 0.2], [0.3, 0.0, 0.1]])
    def test_savings_rate_by_skill_is_flat(self, closure: str, by_skill: list) -> None:
        """savings_rate_by_skill on the skill fixture keeps an unshocked run flat to 1e-9."""
        m = _model(_make_skill_data_dict(), n_periods=120,
                   savings_rate_by_skill=by_skill, **CLOSURES[closure])
        assert m.savings_rate_r[0] > 0.0
        assert _drift(m.run_model(validate=True)) <= 1e-9


@pytest.fixture(scope="module", params=["example_data.pkl", "example_data_2region.pkl"])
def pickle_data(request) -> dict:
    """Return one of the 148-sector example tables."""
    path = DATA_DIR / request.param
    if not path.exists():
        pytest.skip(f"{path} not available")
    with open(path, "rb") as fh:
        return pickle.load(fh)


PICKLE_SETTINGS = [
    {},
    {"investment_closure": "savings_driven", "savings_rate": 0.1, "income_tax_rate": 0.1},
    {"investment_closure": "accelerator", "gov_income_elasticity": 0.5,
     "household_closure_mode": "scarred", "income_tax_rate": 0.15},
    {"investment_closure": "savings_driven", "investment_savings_scope": "national",
     "gov_revenue_recycling": 1.0, "income_tax_rate": 0.15, "c_other_coef": 0.3},
]


class TestStationarityPickles:
    """The 148-sector example tables stay flat under a reduced set of settings."""

    @pytest.mark.parametrize("settings", PICKLE_SETTINGS,
                             ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()) or "default")
    def test_unshocked_run_is_flat(self, pickle_data: dict, settings: dict) -> None:
        """max |gdp_t / gdp_0 - 1| <= 1e-9 over 120 periods."""
        m = _model(pickle_data, n_periods=120, **settings)
        assert _drift(m.run_model(validate=True)) <= 1e-9


# Savings-driven closure
class TestSavingsDriven:
    """Investment moves one for one in levels with lagged aggregate savings."""

    @pytest.mark.parametrize("fixture", ["two_region", "bilateral", "wide"])
    @pytest.mark.parametrize("household", [{}, {"income_tax_rate": 0.1, "savings_rate": 0.1},
                                           {"household_closure_mode": "scarred"}])
    def test_investment_change_equals_lagged_savings_change(self, fixture: str, household: dict) -> None:
        """With alpha = 1, EMA 1 and no cap, I_t - I_0 = S_{t-1} - S_0 in every period."""
        m = _model(FIXTURES[fixture](), n_periods=30, investment_closure="savings_driven",
                   investment_adj_speed=1.0, investment_savings_ema=1.0,
                   investment_scale_growth_cap=None, **household)
        m.apply_consumption_shock(start=3, duration=3, intensity=0.2)
        rec = _record_demand(m)
        res = m.run_model(validate=True)

        s = res["savings"]
        inv0 = float(np.sum(m.inv_agg_base))
        demanded = np.array([rec[t]["investment"] for t in range(1, m.TT)])
        np.testing.assert_allclose(demanded - inv0, s[:-1] - s[0], rtol=0, atol=1e-9 * inv0)

        realised = res["realised_investment"].sum(axis=0)
        unrationed = [t for t in range(1, m.TT) if rec[t]["unrationed"]]
        moved = [t for t in unrationed if abs(s[t - 1] - s[0]) > 1e-3 * inv0]
        assert len(moved) >= 5, f"too few unrationed periods with a savings change: {moved}"
        for t in unrationed:
            assert abs((realised[t] - inv0) - (s[t - 1] - s[0])) <= 1e-9 * inv0, f"t={t}"

    def test_zero_base_savings_runs_flat_and_finite(self) -> None:
        """The 3-sector fixture has base savings exactly 0 and stays flat and finite at T=120."""
        m = _model(_make_data_dict(), n_periods=120, investment_closure="savings_driven")
        res = m.run_model(validate=True)
        assert abs(res["savings"][0]) <= 1e-12 * res["gdp"][0]
        for key in ("gdp", "realised_investment", "savings"):
            assert np.all(np.isfinite(res[key]))
        assert _drift(res) <= 1e-12

    def test_dampens_consumption_shock(self) -> None:
        """A consumption cut raises savings and investment: GDP above fixed at t=4, 5."""
        res = {}
        for closure in ("fixed", "savings_driven"):
            m = _model(_make_wide_data_dict(), n_periods=12, investment_closure=closure)
            _shock(m, "consumption")
            res[closure] = m.run_model()
        for t in (4, 5):
            assert res["savings_driven"]["gdp"][t] > res["fixed"]["gdp"][t]


class TestReturnToBase:
    """GDP returns to its base level after a temporary shock under the endogenous closures."""

    @pytest.mark.parametrize("shock", ["consumption", "output_constraint"])
    @pytest.mark.parametrize("hcm", ["return_to_base", "scarred"])
    @pytest.mark.parametrize("closure", ["savings_driven", "accelerator"])
    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "row"])
    def test_gdp_returns_to_base(self, fixture: str, closure: str, hcm: str, shock: str) -> None:
        """|gdp[-1] / gdp[0] - 1| < 1e-6 at T=120 after a 3-period shock."""
        m = _model(FIXTURES[fixture](), n_periods=120, investment_closure=closure,
                   household_closure_mode=hcm)
        _shock(m, shock)
        res = m.run_model(validate=True)
        assert np.min(res["gdp"]) < 0.95 * res["gdp"][0]
        assert abs(res["gdp"][-1] / res["gdp"][0] - 1.0) < 1e-6

    @pytest.mark.parametrize("shock", ["consumption", "output_constraint"])
    @pytest.mark.parametrize("hcm", ["return_to_base", "scarred"])
    @pytest.mark.parametrize("closure", ["savings_driven", "accelerator"])
    def test_wide_fixture_returns_to_base(self, closure: str, hcm: str, shock: str) -> None:
        """Wide fixture: back to base to 1e-6 at T=120; accelerator + scarred at T=240."""
        slow = closure == "accelerator" and hcm == "scarred"
        m = _model(_make_wide_data_dict(), n_periods=240 if slow else 120,
                   investment_closure=closure, household_closure_mode=hcm)
        _shock(m, shock)
        res = m.run_model()
        gdp = res["gdp"] / res["gdp"][0]
        if slow:
            assert 1e-6 < abs(gdp[119] - 1.0) < 1e-4
        assert abs(gdp[-1] - 1.0) < 1e-6


# National savings scope
class TestNationalScope:
    """investment_savings_scope="national": GDP less household and government absorption."""

    @staticmethod
    def _national(m: InputOutputModel, r: dict) -> np.ndarray:
        """National savings per period: GDP - C / (1 - nu) - realised government spending."""
        absorbed = (r["consumption_by_hh_region"] / (1.0 - m.c_other_coef_r)[:, None]).sum(axis=0)
        return r["gdp"] - absorbed - r["realised_government"].sum(axis=0)

    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide"])
    @pytest.mark.parametrize("settings", [
        {},
        {"gov_income_elasticity": 0.5},
        {"household_closure_mode": "scarred", "c_other_coef": 0.2},
        {"household_rate_mode": "shift", "income_tax_rate": 0.1, "gov_revenue_recycling": 0.5},
    ], ids=["default", "gov_elastic", "scarred_other_outlays", "shift_tax_recycling"])
    def test_investment_change_equals_lagged_national_savings_change(
        self, fixture: str, settings: dict
    ) -> None:
        """Demanded investment at t is I0 + N_{t-1} - N_0, floored at zero, in every period."""
        m = _model(FIXTURES[fixture](), n_periods=20, investment_closure="savings_driven",
                   investment_savings_scope="national", **settings)
        m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        rec = _record_demand(m)
        r = m.run_model(validate=True)
        nat, inv0 = self._national(m, r), float(np.sum(m.inv_agg_base))
        assert np.max(np.abs(nat - nat[0])) > 1e-3 * inv0
        if "gov_income_elasticity" in settings:
            gov = r["realised_government"].sum(axis=0)
            assert np.max(np.abs(gov - gov[0])) > 1e-3 * gov[0]
        for t in range(1, m.TT):
            expected = max(inv0 + nat[t - 1] - nat[0], 0.0)
            assert rec[t]["investment"] == pytest.approx(expected, rel=1e-10, abs=1e-10 * inv0), f"t={t}"

    @pytest.mark.parametrize("fixture", ["two_region", "wide"])
    def test_income_tax_is_a_transfer_under_national_scope(self, fixture: str) -> None:
        """An income tax moves saving from households to government, not national savings."""
        res = {}
        for scope in ("national", "household"):
            for tax in (0.0, 0.2):
                m = _model(FIXTURES[fixture](), n_periods=20, investment_closure="savings_driven",
                           investment_savings_scope=scope, income_tax_rate=tax)
                m.output_constraint_[:, 3:6] = 0.7 * m.x0[:, None]
                res[scope, tax] = m.run_model()
        np.testing.assert_allclose(res["national", 0.2]["gdp"], res["national", 0.0]["gdp"],
                                   rtol=1e-12)
        dev = np.abs(res["household", 0.2]["gdp"] - res["household", 0.0]["gdp"])
        assert dev.max() > 1e-6 * res["household", 0.0]["gdp"][0]

    @pytest.mark.parametrize("fixture", ["minimal", "two_region", "bilateral", "wide"])
    def test_shift_mode_tax_lowers_household_scope_investment_only(self, fixture: str) -> None:
        """Under "shift" a tax of 0.1 cuts household savings by the revenue, not national ones."""
        rec, res, models = {}, {}, {}
        for scope in ("household", "national"):
            m = _model(FIXTURES[fixture](), n_periods=12, investment_closure="savings_driven",
                       investment_savings_scope=scope, household_rate_mode="shift",
                       income_tax_rate=0.1)
            rec[scope] = _record_demand(m)
            res[scope] = m.run_model()
            models[scope] = m
        inv0 = float(np.sum(models["household"].inv_agg_base))
        tax = res["household"]["income_tax_regional"].sum(axis=0)
        s = res["household"]["savings"]
        assert tax[0] == 0.0 and tax[1] > 0.0
        assert s[0] == pytest.approx(models["household"].base_savings_total, abs=1e-12)
        assert rec["household"][1]["investment"] == pytest.approx(inv0, rel=1e-12)
        assert rec["national"][1]["investment"] == pytest.approx(inv0, rel=1e-12)
        assert rec["household"][2]["investment"] == pytest.approx(
            max(inv0 + s[1] - s[0], 0.0), rel=1e-12, abs=1e-12)
        assert rec["household"][2]["investment"] < inv0 < rec["national"][2]["investment"]


# Accelerator closure
class TestAccelerator:
    """Investment follows lagged GDP with elasticity investment_accelerator."""

    @pytest.mark.parametrize("shock", ["consumption", "output_constraint"])
    def test_zero_accelerator_equals_fixed(self, shock: str) -> None:
        """investment_accelerator=0 reproduces the fixed closure exactly."""
        res = []
        for kw in ({}, {"investment_closure": "accelerator", "investment_accelerator": 0.0}):
            m = _model(_make_bilateral_data_dict(), n_periods=30, **kw)
            _shock(m, shock)
            res.append(m.run_model())
        for key, value in res[0].items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(res[1][key], value, err_msg=key)

    @pytest.mark.parametrize("fixture", ["two_region", "bilateral", "wide", "row"])
    def test_larger_accelerator_deepens_trough(self, fixture: str) -> None:
        """Trough of gdp / gdp[0] under a consumption shock: fixed > 0.5 > 1.0 > 1.5."""
        troughs = []
        for acc in (None, 0.5, 1.0, 1.5):
            kw = {} if acc is None else {"investment_closure": "accelerator", "investment_accelerator": acc}
            m = _model(FIXTURES[fixture](), n_periods=20, **kw)
            _shock(m, "consumption")
            res = m.run_model()
            troughs.append(float(np.min(res["gdp"] / res["gdp"][0])))
        assert troughs[0] > troughs[1] > troughs[2] > troughs[3], troughs

    @pytest.mark.parametrize("shock, window", [("consumption", range(3, 6)),
                                               ("output_constraint", range(6, 13))])
    @pytest.mark.parametrize("fixture", ["two_region", "bilateral", "wide", "row"])
    def test_gdp_at_or_below_fixed(self, fixture: str, shock: str, window: range) -> None:
        """Accelerator GDP <= fixed during a consumption shock and an output-constraint recovery."""
        res = {}
        for closure in ("fixed", "accelerator"):
            m = _model(FIXTURES[fixture](), n_periods=15, investment_closure=closure)
            _shock(m, shock)
            res[closure] = m.run_model()
        gdp0 = res["fixed"]["gdp"][0]
        for t in window:
            assert res["accelerator"]["gdp"][t] <= res["fixed"]["gdp"][t] + 1e-12 * gdp0, f"t={t}"
        lost = sum(res["fixed"]["gdp"][t] - res["accelerator"]["gdp"][t] for t in window)
        assert lost > 0.0


# Government closure
class TestGovernmentClosure:
    """Income elasticity of government spending and income-tax revenue recycling."""

    @pytest.mark.parametrize("eta", [0.5, 1.0])
    @pytest.mark.parametrize("fixture", ["two_region", "bilateral"])
    def test_elasticity_on_production_income(self, fixture: str, eta: float) -> None:
        """G_t / G_0 = 1 + eta (Y_{t-1} / Y_0 - 1) with Y production income, also when W > 0."""
        m = _model(FIXTURES[fixture](), n_periods=30, gov_income_elasticity=eta)
        assert np.any(m._baseline_income_wedge_r > 0)
        m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        rec = _record_demand(m)
        res = m.run_model(validate=True)

        g0 = float(np.sum(m.gov_agg_base))
        y = res["household_income_regional"].sum(axis=0)
        predicted = 1.0 + eta * (y[:-1] / y[0] - 1.0)
        demanded = np.array([rec[t]["government"] for t in range(1, m.TT)]) / g0
        np.testing.assert_allclose(demanded, predicted, rtol=1e-9)

        realised = res["realised_government"].sum(axis=0) / g0
        checked = [t for t in range(1, m.TT) if rec[t]["unrationed"]]
        assert any(abs(predicted[t - 1] - 1.0) > 1e-3 for t in checked)
        for t in checked:
            assert realised[t] == pytest.approx(predicted[t - 1], rel=1e-9), f"t={t}"

    @pytest.mark.parametrize("fixture", ["two_region", "bilateral"])
    def test_revenue_recycling(self, fixture: str) -> None:
        """Shift mode, tax 0.1: recycling 1 adds lagged tax revenue to government spending."""
        res, rec, models = {}, {}, {}
        for recycling in (1.0, 0.0):
            m = _model(FIXTURES[fixture](), n_periods=20, household_rate_mode="shift",
                       income_tax_rate=0.1, gov_revenue_recycling=recycling)
            assert m.base_tax_revenue_total == 0.0
            m.apply_consumption_shock(start=1, duration=10, intensity=0.3)
            rec[recycling] = _record_demand(m)
            res[recycling] = m.run_model(validate=True)
            models[recycling] = m

        g0 = float(np.sum(models[1.0].gov_agg_base))
        r = res[1.0]
        tax = r["income_tax_regional"].sum(axis=0)
        realised = r["realised_government"].sum(axis=0)
        # The base year carries no tax, so recycled revenue first appears at t=2.
        assert tax[0] == 0.0
        checked = [t for t in range(2, 20) if rec[1.0][t]["unrationed"]]
        assert len(checked) >= 5
        for t in range(1, 20):
            assert rec[1.0][t]["government"] == pytest.approx(g0 + tax[t - 1], rel=1e-12)
        for t in checked:
            assert tax[t - 1] > 0.0
            assert realised[t] == pytest.approx(g0 + tax[t - 1], rel=1e-12), f"t={t}"

        # Recycling 0: demanded government spending stays at G0.
        for t in range(1, 20):
            assert rec[0.0][t]["government"] == pytest.approx(g0, rel=1e-12)
            if rec[0.0][t]["unrationed"]:
                assert res[0.0]["realised_government"][:, t].sum() == pytest.approx(g0, rel=1e-12)


# Config validation
class TestClosureConfigValidation:
    """Invalid closure options raise ValueError in ModelConfig."""

    @pytest.mark.parametrize("kwargs", [
        {"investment_closure": "bogus"},
        {"investment_closure": "Keynes"},
        {"investment_savings_scope": "global"},
        {"investment_accelerator": -0.1},
        {"investment_accelerator": float("nan")},
        {"investment_accelerator": "fast"},
        {"gov_revenue_recycling": -0.01},
        {"gov_revenue_recycling": 1.01},
        {"household_rate_mode": "Benchmark"},
        {"household_rate_mode": None},
    ])
    def test_invalid_option_raises(self, kwargs: dict) -> None:
        """Each bad value raises ValueError."""
        with pytest.raises(ValueError):
            ModelConfig(**kwargs)

    @pytest.mark.parametrize("kwargs", [
        {"investment_closure": "accelerator", "investment_accelerator": 0.0},
        {"investment_savings_scope": "national"},
        {"gov_revenue_recycling": 0.0},
        {"gov_revenue_recycling": 1.0},
        {"household_rate_mode": "shift"},
    ])
    def test_boundary_values_accepted(self, kwargs: dict) -> None:
        """Boundary and valid values construct without error."""
        config = ModelConfig(**kwargs)
        for key, value in kwargs.items():
            assert getattr(config, key) == value
