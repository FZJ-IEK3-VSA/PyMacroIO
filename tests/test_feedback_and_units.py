"""LES booking, feedback gains, growth cap, government rule, units and direct imports."""

from __future__ import annotations

import copy
import logging
import pickle
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    _make_bilateral_data_dict,
    _make_row_data_dict,
    _make_two_region_data_dict,
    _make_wide_data_dict,
)
from test_investment_closures import _model, _record_demand
from test_shocks import _bilateral_model, _supplement_model

EXAMPLE_1R = Path(__file__).resolve().parents[1] / "data" / "example_data.pkl"
FLOW_KEYS = ("Z0", "cons_vec", "gov_vec", "inv_vec", "invnt_vec", "exp_vec",
             "l0", "cap0", "tax0", "imp0", "profits0", "l0_by_skill", "x0")

ACC = {"investment_closure": "accelerator"}
SAV_HH = {"investment_closure": "savings_driven"}
SAV_NAT = {"investment_closure": "savings_driven", "investment_savings_scope": "national"}
TWO_FIXTURES = {"wide": _make_wide_data_dict, "two_region": _make_two_region_data_dict}


def _scaled(d: dict, k: float) -> dict:
    """Return a copy of d with every money flow multiplied by k."""
    out = copy.deepcopy(d)
    for key in FLOW_KEYS:
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float64) * k
    if "consumer_taxes_total" in out:
        out["consumer_taxes_total"] = float(out["consumer_taxes_total"]) * k
    if "fd_imports_totals" in out:
        out["fd_imports_totals"] = {a: float(b) * k for a, b in out["fd_imports_totals"].items()}
    return out


def _demanded_investment(rec: dict, T: int, I0: float) -> np.ndarray:
    """Demanded investment per period, with the base year at index 0."""
    return np.array([I0] + [rec[t]["investment"] for t in range(1, T)])


def _national(m, r: dict) -> np.ndarray:
    """GDP less household absorption and realised government, per period."""
    absorbed = (r["consumption_by_hh_region"] / (1.0 - m.c_other_coef_r)[:, None]).sum(axis=0)
    return r["gdp"] - absorbed - r["realised_government"].sum(axis=0)


# LES regional booking
class TestLesRegionalBooking:
    def test_regional_consumption_adds_up_under_les_and_rationing(self) -> None:
        """Regional consumption sums to realised consumption under LES with rationing."""
        m = _model(_make_wide_data_dict(), 12, household_closure_mode="scarred",
                   subsistence_shares=0.5)
        m.output_constraint_[:, 3:7] = 0.3 * m.x0[:, None]
        r = m.run_model(validate=True)
        np.testing.assert_allclose(r["consumption_by_hh_region"].sum(axis=0),
                                   r["realised_consumption"].sum(axis=0), rtol=1e-9)


# Investment loop gain
class TestInvestmentLoopGain:
    @pytest.mark.parametrize("hcm", ["scarred", "return_to_base"])
    def test_zero_for_fixed_and_proportional_to_accelerator(self, hcm: str) -> None:
        d = _make_wide_data_dict()
        assert _model(d, 5, household_closure_mode=hcm).investment_loop_gain() == 0.0
        g1 = _model(d, 5, household_closure_mode=hcm, **ACC).investment_loop_gain()
        g2 = _model(d, 5, household_closure_mode=hcm, investment_accelerator=2.5,
                    **ACC).investment_loop_gain()
        assert g1 > 0
        assert g2 == pytest.approx(2.5 * g1, rel=1e-12)

    @pytest.mark.parametrize("hcm", ["scarred", "return_to_base"])
    @pytest.mark.parametrize("fixture", list(TWO_FIXTURES))
    def test_gain_matches_measured_response(self, fixture: str, hcm: str) -> None:
        """The gain equals the settled response to a permanent 1% investment cut (fixed closure)."""
        f = TWO_FIXTURES[fixture]
        gains = {
            "acc": _model(f(), 5, household_closure_mode=hcm, **ACC).investment_loop_gain(),
            "hh": _model(f(), 5, household_closure_mode=hcm, **SAV_HH).investment_loop_gain(),
            "nat": _model(f(), 5, household_closure_mode=hcm, **SAV_NAT).investment_loop_gain(),
        }
        T = 200
        m = _model(f(), T, household_closure_mode=hcm)
        base = m.run_model()
        m.fd_investment_[:, 1:] *= 0.99
        cut = m.run_model()
        I0 = float(np.sum(m.inv_agg_base))
        dI = -0.01 * I0
        measured = {
            "acc": ((cut["gdp"][-1] - base["gdp"][-1]) / base["gdp"][0]) / (dI / I0),
            "hh": (cut["savings_regional"][:, -1].sum() - base["savings_regional"][:, -1].sum()) / dI,
            "nat": (_national(m, cut)[-1] - _national(m, base)[-1]) / dI,
        }
        for key in gains:
            assert measured[key] == pytest.approx(gains[key], rel=1e-6), key

    def test_stability_threshold_and_warning(self, caplog) -> None:
        """Below gain 1 a 1% shock dies out (T=200); above it the economy does not return."""
        d = _make_wide_data_dict()
        g1 = _model(d, 5, household_closure_mode="scarred", **ACC).investment_loop_gain()
        T = 200
        drift = {}
        for factor in (0.8, 1.3):
            m = _model(d, T, household_closure_mode="scarred",
                       investment_accelerator=factor / g1, **ACC)
            assert m.investment_loop_gain() == pytest.approx(factor, rel=1e-12)
            m.apply_consumption_shock(start=3, duration=3, intensity=0.01)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
                gdp = m.run_model()["gdp"]
            warned = any("feedback gain" in rec.getMessage() for rec in caplog.records)
            assert warned == (factor > 1.0)
            drift[factor] = abs(gdp[-1] / gdp[0] - 1.0)
        assert drift[0.8] < 1e-3      # 1.2e-4 at T=200
        assert drift[1.3] > 0.1       # 0.31: investment runs down to zero


# Additive growth cap
class TestDemandFeedbackGain:
    """The dominant eigenvalue of the demand response covers government and investment loops."""

    @pytest.mark.parametrize("closure", [ACC, SAV_HH, SAV_NAT])
    def test_agrees_with_investment_gain(self, closure: dict) -> None:
        # With no endogenous government the two measures cross one together.
        m = _model(_make_wide_data_dict(), 4, household_closure_mode="scarred", **closure)
        assert m.investment_loop_gain() < 1.0 and m.demand_feedback_gain() < 1.0
        psi = 1.05 / _model(
            _make_wide_data_dict(), 4, household_closure_mode="scarred", **ACC
        ).investment_loop_gain()
        hot = _model(_make_wide_data_dict(), 4, household_closure_mode="scarred",
                     investment_accelerator=psi, **ACC)
        assert hot.investment_loop_gain() == pytest.approx(1.05, rel=1e-9)
        assert hot.demand_feedback_gain() > 1.0

    def test_fixed_investment_is_stable_without_government_rule(self) -> None:
        m = _model(_make_wide_data_dict(), 4, household_closure_mode="scarred")
        assert m.investment_loop_gain() == 0.0
        assert m.demand_feedback_gain() < 1.0

    def test_government_elasticity_threshold_and_warning(self, caplog) -> None:
        """An income-elastic government can destabilise the base year with investment fixed."""
        def build(eta: float, T: int = 4, **kw):
            return _model(_make_wide_data_dict(), T, household_closure_mode="scarred",
                          gov_income_elasticity=eta, **kw)
        lo, hi = 0.0, 12.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if build(mid).demand_feedback_gain() < 1.0 else (lo, mid)
        threshold = 0.5 * (lo + hi)
        assert 1.0 < threshold < 12.0
        for factor, stable in ((0.8, True), (1.3, False)):
            m = build(factor * threshold, 300)
            m.apply_consumption_shock(3, 3, 0.01)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
                gdp = m.run_model()["gdp"]
            warned = any("feedback gain" in rec.getMessage() for rec in caplog.records)
            assert warned is (not stable)
            assert bool(abs(gdp[-1] / gdp[0] - 1.0) < 1e-3) is stable
        # The investment closure cannot be judged once the government loop diverges.
        assert build(1.3 * threshold, **ACC).investment_loop_gain() == float("inf")

    def test_recycling_raises_the_gain(self) -> None:
        base = dict(household_closure_mode="scarred", income_tax_rate=0.2)
        g0 = _model(_make_wide_data_dict(), 4, **base).demand_feedback_gain()
        g1 = _model(_make_wide_data_dict(), 4, gov_revenue_recycling=1.0, **base).demand_feedback_gain()
        assert g0 < g1 < 1.0


class TestGainUnderOtherSettings:
    """The loop gain equals the measured response with tax, government rules and LES active."""

    SETTINGS = {
        "tax_scarred": dict(household_closure_mode="scarred", income_tax_rate=0.2, c_other_coef=0.1),
        "gov_elastic": dict(household_closure_mode="scarred", gov_income_elasticity=0.4),
        "recycling": dict(household_closure_mode="scarred", income_tax_rate=0.2,
                          gov_revenue_recycling=0.6),
        "les": dict(household_closure_mode="scarred", subsistence_shares=[0.585, 0.364, 0.947]),
    }

    @pytest.mark.parametrize("name", list(SETTINGS))
    def test_gain_matches_measured_response(self, name: str) -> None:
        from conftest import _make_data_dict
        kw = self.SETTINGS[name]
        gains = {key: _model(_make_data_dict(), 5, **kw, **closure).investment_loop_gain()
                 for key, closure in (("acc", ACC), ("hh", SAV_HH), ("nat", SAV_NAT))}
        m = _model(_make_data_dict(), 300, **kw)
        base = m.run_model()
        m.fd_investment_[:, 1:] *= 0.999
        cut = m.run_model()
        I0 = float(np.sum(m.inv_agg_base))
        dI = -0.001 * I0
        measured = {
            "acc": ((cut["gdp"][-1] - base["gdp"][-1]) / base["gdp"][0]) / (dI / I0),
            "hh": (cut["savings_regional"][:, -1].sum() - base["savings_regional"][:, -1].sum()) / dI,
            "nat": (_national(m, cut)[-1] - _national(m, base)[-1]) / dI,
        }
        for key in gains:
            assert measured[key] == pytest.approx(gains[key], rel=1e-5, abs=1e-9), key

    def test_les_gain_uses_marginal_shares(self) -> None:
        from conftest import _make_data_dict
        kw = dict(household_closure_mode="scarred", **ACC)
        plain = _model(_make_data_dict(), 5, **kw).demand_feedback_gain()
        uniform = _model(_make_data_dict(), 5, subsistence_shares=0.5, **kw).demand_feedback_gain()
        skewed = _model(_make_data_dict(), 5, subsistence_shares=[0.585, 0.364, 0.947],
                        **kw).demand_feedback_gain()
        assert uniform == pytest.approx(plain, rel=1e-12)
        assert abs(skewed - plain) > 1e-4

    def test_national_signal_counts_direct_household_imports(self) -> None:
        """Demanded investment follows GDP less absorption, direct imports included."""
        m = _bilateral_model(_make_bilateral_data_dict(), row_region=None, import_flexibility=0.5,
                             **SAV_NAT)
        for t in range(3, 7):
            m.apply_bilateral_delivery_shock("R0:gas", 0, t, capacity_pct=0.0)
        rec = _record_demand(m)
        r = m.run_model(validate=True)
        direct = r["household_import_supplement"].sum(axis=0)
        assert direct[3:7].min() > 0
        nat = _national(m, r) - direct
        inv0 = float(np.sum(m.inv_agg_base))
        for t in range(1, m.TT):
            expected = max(inv0 + nat[t - 1] - nat[0], 0.0)
            assert rec[t]["investment"] == pytest.approx(expected, rel=1e-10, abs=1e-10 * inv0), t


class TestGovernmentLoopGain:
    def test_sign_and_size(self) -> None:
        d = _make_wide_data_dict()
        assert _model(d, 4).government_loop_gain() == 0.0
        up = _model(d, 4, gov_income_elasticity=0.5).government_loop_gain()
        down = _model(d, 4, gov_income_elasticity=-0.5).government_loop_gain()
        assert up > 0 and down == pytest.approx(-up, rel=1e-12)

    @pytest.mark.parametrize("eta, warned", [(-0.5, False), (-12.0, True)])
    def test_overshoot_warning(self, eta: float, warned: bool, caplog) -> None:
        m = _model(_make_wide_data_dict(), 600, gov_income_elasticity=eta)
        m.fd_investment_[:, 1:5] *= 0.99
        with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
            gdp = m.run_model()["gdp"]
        assert any("may overshoot" in rec.getMessage() for rec in caplog.records) is warned
        assert bool(abs(gdp[-1] / gdp[0] - 1.0) < 1e-3) is (not warned)

    def test_no_leakage_table_warns_under_national_scope(self, caplog) -> None:
        """With no imports national savings move one for one with investment: gain one."""
        d = _make_wide_data_dict()
        d["cap0"] = np.asarray(d["cap0"], dtype=float) + np.asarray(d["imp0"], dtype=float)
        d["imp0"] = np.zeros_like(np.asarray(d["imp0"], dtype=float))
        m = _model(d, 200, **SAV_NAT)
        assert m.investment_loop_gain() == pytest.approx(1.0, abs=1e-9)
        m.fd_investment_[:, 1:5] *= 0.99
        with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
            gdp = m.run_model()["gdp"]
        assert any("feedback gain" in rec.getMessage() for rec in caplog.records)
        assert abs(gdp[-1] / gdp[0] - 1.0) > 1e-3


    @pytest.mark.parametrize("gain, warned", [(1.0 - 1e-12, True), (1.0 - 1e-6, False)])
    def test_warning_allows_for_rounding_at_one(self, gain, warned, caplog, monkeypatch) -> None:
        m = _model(_make_wide_data_dict(), 4, **SAV_NAT)
        monkeypatch.setattr(m, "demand_feedback_gain", lambda: gain)
        with caplog.at_level(logging.WARNING, logger="pyMacroIO.model"):
            m.run_model()
        assert any("feedback gain" in rec.getMessage() for rec in caplog.records) is warned


class TestAdditiveGrowthCap:
    @pytest.mark.parametrize("hcm", ["return_to_base", "scarred"])
    @pytest.mark.parametrize("closure", [
        {**ACC, "investment_accelerator": 3.0}, SAV_HH, SAV_NAT,
    ], ids=["accelerator", "savings_household", "savings_national"])
    def test_rise_never_exceeds_cap(self, closure: dict, hcm: str) -> None:
        cap, T = 0.01, 60
        m = _model(_make_wide_data_dict(), T, household_closure_mode=hcm,
                   investment_scale_growth_cap=cap, **closure)
        m.apply_consumption_shock(start=3, duration=4, intensity=0.3)
        rec = _record_demand(m)
        m.run_model()
        I0 = float(np.sum(m.inv_agg_base))
        rise = np.diff(_demanded_investment(rec, T, I0) / I0)
        assert rise.max() <= cap + 1e-12
        assert np.any(rise > cap - 1e-12)  # the cap binds at least once

    def test_larger_shock_does_not_recover_faster(self) -> None:
        """With an additive cap GDP at t=119 falls with shock size."""
        out = []
        for size in (0.30, 0.35, 0.60):
            m = _model(_make_wide_data_dict(), 120, household_closure_mode="return_to_base",
                       investment_accelerator=3.0, investment_scale_growth_cap=0.01, **ACC)
            m.apply_consumption_shock(start=3, duration=4, intensity=size)
            gdp = m.run_model()["gdp"]
            out.append(gdp[119] / gdp[0])
        assert out[0] >= out[1] >= out[2]


# Smoothing weight, zero floor, government closure
class TestSmoothingFloorGovernment:
    @pytest.mark.parametrize("closure", [ACC, SAV_HH, SAV_NAT],
                             ids=["accelerator", "savings_household", "savings_national"])
    def test_ema_halves_first_response(self, closure: dict) -> None:
        T = 8
        first = {}
        for w in (1.0, 0.5):
            m = _model(_make_wide_data_dict(), T, household_closure_mode="scarred",
                       investment_savings_ema=w, **closure)
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
            rec = _record_demand(m)
            m.run_model()
            I0 = float(np.sum(m.inv_agg_base))
            dev = _demanded_investment(rec, T, I0) - I0
            k = int(np.argmax(np.abs(dev) > 1e-12 * I0))
            first[w] = (k, dev[k])
        assert first[1.0][0] == first[0.5][0] == 4
        assert first[0.5][1] == pytest.approx(0.5 * first[1.0][1], rel=1e-12)

    @pytest.mark.parametrize("hcm", ["return_to_base", "scarred"])
    @pytest.mark.parametrize("closure", ["accelerator", "savings_household", "savings_national"])
    def test_zero_floor(self, closure: str, hcm: str) -> None:
        """A target scale below zero gives zero demanded investment, never negative."""
        T = 20
        cfg = {"accelerator": {**ACC, "investment_accelerator": 3.0},
               "savings_household": SAV_HH, "savings_national": SAV_NAT}[closure]
        m = _model(_make_wide_data_dict(), T, household_closure_mode=hcm, **cfg)
        if closure == "accelerator":
            m.output_constraint_[:, 3:8] = 0.05 * m.x0[:, None]   # deep slump
        else:
            m.epsilon_[3:6] = -1.0                                 # consumption boom drains savings
        rec = _record_demand(m)
        r = m.run_model(validate=True)
        I0 = float(np.sum(m.inv_agg_base))
        inv = _demanded_investment(rec, T, I0)
        if closure == "accelerator":
            target = 1.0 + 3.0 * (r["gdp"] / r["gdp"][0] - 1.0)
        elif closure == "savings_household":
            S = r["savings_regional"].sum(axis=0)
            target = 1.0 + (S - S[0]) / I0
        else:
            nat = _national(m, r)
            target = 1.0 + (nat - nat[0]) / I0
        target = target[:-1]  # the signal at t-1 sets investment at t
        assert target.min() < 0.0
        assert inv.min() >= 0.0
        np.testing.assert_allclose(inv[1:] / I0, np.maximum(target, 0.0), rtol=0, atol=1e-9)

    @pytest.mark.parametrize("hcm", ["return_to_base", "scarred"])
    @pytest.mark.parametrize("fixture", list(TWO_FIXTURES))
    def test_government_elasticity_plus_recycling(self, fixture: str, hcm: str) -> None:
        T = 15
        m = _model(TWO_FIXTURES[fixture](), T, household_closure_mode=hcm,
                   gov_income_elasticity=0.5, gov_revenue_recycling=1.0,
                   household_rate_mode="shift", income_tax_rate=0.1)
        m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        rec = _record_demand(m)
        r = m.run_model(validate=True)
        G0 = float(np.sum(m.gov_agg_base))
        Y = r["household_income_regional"].sum(axis=0)
        tax = r["income_tax_regional"].sum(axis=0)
        assert tax[0] == 0.0  # shift mode: no base-year income tax
        expected = np.array([G0 * (1 + 0.5 * (Y[t - 1] / Y[0] - 1)) + (tax[t - 1] - 0.0)
                             for t in range(1, T)])
        got = np.array([rec[t]["government"] for t in range(1, T)])
        assert np.ptp(got) > 0.1 * G0
        np.testing.assert_allclose(got, expected, rtol=1e-12)


# Units
class TestUnits:
    @staticmethod
    def _path(d: dict) -> np.ndarray:
        m = _model(d, 40, household_closure_mode="scarred", gov_income_elasticity=0.5, **ACC)
        m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        gdp = m.run_model(validate=True)["gdp"]
        return gdp / gdp[0]

    def test_gdp_path_scale_free(self) -> None:
        ref = self._path(_make_two_region_data_dict())
        assert ref.min() < 0.99
        for k in (1e6, 1e-6, 1e-9):
            np.testing.assert_allclose(self._path(_scaled(_make_two_region_data_dict(), k)),
                                       ref, rtol=1e-9, err_msg=f"scale {k}")

    @pytest.mark.skipif(not EXAMPLE_1R.exists(), reason="example_data.pkl not present")
    def test_example_pickle_scaled_up_validates(self) -> None:
        with open(EXAMPLE_1R, "rb") as fh:
            d = pickle.load(fh)
        m = _model(_scaled(d, 1e6), 4, household_closure_mode="scarred", **ACC)
        m.apply_consumption_shock(start=1, duration=2, intensity=0.2)
        m.run_model(validate=True)

    @pytest.mark.parametrize("shock", ["consumption", "output"])
    def test_frozen_region_small_units(self, shock: str) -> None:
        m = _model(_scaled(_make_two_region_data_dict(), 1e-6), 20, n_regions=2,
                   household_closure_mode=["frozen", "scarred"], gov_income_elasticity=0.5, **ACC)
        if shock == "consumption":
            m.apply_consumption_shock(start=3, duration=4, intensity=0.4, region=1)
        else:
            m.output_constraint_[:, 3:7] = 0.5 * m.x0[:, None]
        r = m.run_model(validate=True)
        cdt = r["consumption_demand_regional"]
        np.testing.assert_allclose(cdt[0], cdt[0, 0], rtol=1e-12)
        assert np.ptp(cdt[1]) > 0.1 * cdt[1, 0]

    @pytest.mark.parametrize("k", [1e-9, 1e-12])
    def test_import_supplement_scale_free(self, k: float) -> None:
        def run(d):
            m = _model(d, 40, import_flexibility=0.8)
            m.output_constraint_[0, 3:40] = 0.7 * m.x0[0]
            r = m.run_model(validate=True)
            return r["gdp"] / r["gdp"][0], r["import_supplement"].sum()
        ref_path, ref_supp = run(_make_row_data_dict())
        path, supp = run(_scaled(_make_row_data_dict(), k))
        assert supp / k == pytest.approx(ref_supp, rel=1e-9)
        np.testing.assert_allclose(path, ref_path, rtol=1e-9)


# Direct household imports
class TestDirectHouseholdImports:
    @staticmethod
    def _check_accounts(m, r: dict, his: np.ndarray) -> None:
        np.testing.assert_allclose(r["consumption_by_hh_region"].sum(axis=0),
                                   r["realised_consumption"].sum(axis=0), rtol=1e-12)
        expected = (r["disposable_income_regional"]
                    - r["consumption_by_hh_region"] / (1.0 - m.c_other_coef_r)[:, None] - his)
        np.testing.assert_allclose(r["savings_regional"], expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("buyer", [0, 1])
    def test_unsourced_good_imported_directly(self, buyer: int) -> None:
        d = _make_bilateral_data_dict()
        m = _bilateral_model(d, row_region=None, import_flexibility=0.5)
        for t in range(3, 7):
            m.apply_bilateral_delivery_shock("R0:gas", buyer, t, capacity_pct=0.0)
        r = m.run_model(validate=True)
        his = r["household_import_supplement"]
        assert his.shape == (m.n_regions, m.TT)
        assert np.all(his[buyer, 3:7] > 0)
        assert np.all(np.delete(his, np.s_[3:7], axis=1) == 0)
        assert np.all(np.delete(his, buyer, axis=0) == 0)
        assert np.all(r["household_supplement"] == 0)
        self._check_accounts(m, r, his)

    def test_mapped_source_unchanged(self) -> None:
        """With a RoW source the direct-import array stays zero."""
        m = _supplement_model(_make_row_data_dict(), import_flexibility=0.5)
        for t in range(3, 12):
            m.apply_bilateral_delivery_shock("A", "domestic", t, capacity_pct=0.0)
        r = m.run_model(validate=True)
        his = r["household_import_supplement"]
        assert np.all(his == 0)
        assert r["household_supplement"].sum() > 0
        self._check_accounts(m, r, his)
