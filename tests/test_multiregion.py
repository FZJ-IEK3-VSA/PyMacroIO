"""Tests for multi-region behaviour, investment closures, prices and household income."""

from __future__ import annotations

import numpy as np
import pytest

from pyMacroIO.model import InputOutputModel
from pyMacroIO.config import ModelConfig

from conftest import _make_two_region_data_dict


def _closure_model(data_dict: dict, closure: str = "savings_driven", **kwargs) -> InputOutputModel:
    """Return an InputOutputModel with the given investment closure mode."""
    config = ModelConfig(
        n_periods=20,
        time_frequency="quarterly",
        investment_closure=closure,
        investment_adj_speed=1.0,
        investment_savings_ema=1.0,
        **kwargs,
    )
    return InputOutputModel(
        n_periods=20,
        time_frequency="quarterly",
        config=config,
        _data_dict=data_dict,
    )


@pytest.fixture(scope="module")
def two_region_model(two_region_data_dict: dict) -> InputOutputModel:
    """Return a 3-sector, 2-region ``InputOutputModel``."""
    config = ModelConfig(n_periods=10, time_frequency="quarterly")
    return InputOutputModel(
        n_periods=10,
        time_frequency="quarterly",
        config=config,
        _data_dict=two_region_data_dict,
    )


# TestTwoRegionSetup
class TestTwoRegionSetup:
    """Verifies that region assignment is parsed correctly from a region_map."""

    def test_model_has_two_regions(self, two_region_model: InputOutputModel) -> None:
        """Checks that n_regions is 2 when the region_map spans two distinct values."""
        assert two_region_model.n_regions == 2

    def test_region_sector_indices_correct(self, two_region_model: InputOutputModel) -> None:
        """Checks that sectors A and B are in region 0 and sector C is in region 1."""
        assert list(two_region_model.region_sector_indices[0]) == [0, 1]
        assert list(two_region_model.region_sector_indices[1]) == [2]

    def test_x0_unchanged_by_region_assignment(self, two_region_model: InputOutputModel) -> None:
        """Asserts that gross output at base year is independent of the region_map."""
        np.testing.assert_allclose(
            two_region_model.x0,
            [60., 40., 40.],
            rtol=1e-10,
        )


# TestHouseholdIncomeR
class TestHouseholdIncomeR:
    """Verifies the ``_household_income_r`` formula and its floor behaviour."""

    def test_region_0_income_at_base_year(self, two_region_model: InputOutputModel) -> None:
        """Checks that region 0 income equals 34.0 at base-year labour and profit inputs."""
        m = two_region_model
        # Region 0 sectors A and B: l0 = [20, 7], profits0 = [5, 2]
        labour_r0 = 20. + 7.   # 27
        profit_r0 =  5. + 2.   # 7
        baseline_r0 = 27.       # sum of l0 for region 0 sectors
        beta = float(m.benefits_r[0])  # 0.1 by default
        expected = beta * baseline_r0 + (1.0 - beta) * labour_r0 + profit_r0
        result = m._household_income_r(0, labour_r0, profit_r0)
        np.testing.assert_allclose(result, expected, rtol=1e-10)
        np.testing.assert_allclose(result, 34.0, rtol=1e-10)

    def test_region_1_income_at_base_year(self, two_region_model: InputOutputModel) -> None:
        """Checks that region 1 income equals 8.0 at base-year labour and profit inputs."""
        m = two_region_model
        # Region 1 sector C: l0 = 6, profits0 = 2
        labour_r1 = 6.
        profit_r1 = 2.
        baseline_r1 = 6.  # l0[2]
        beta = float(m.benefits_r[1])  # 0.1
        expected = beta * baseline_r1 + (1.0 - beta) * labour_r1 + profit_r1
        result = m._household_income_r(1, labour_r1, profit_r1)
        np.testing.assert_allclose(result, expected, rtol=1e-10)
        np.testing.assert_allclose(result, 8.0, rtol=1e-10)

    def test_income_floor_prevents_zero(self, two_region_model: InputOutputModel) -> None:
        """Verifies that _household_income_r stays positive when variable income is zero."""
        result = two_region_model._household_income_r(0, 0.0, 0.0)
        assert result >= 1e-9
        np.testing.assert_allclose(result, 0.1 * 27.0, rtol=1e-10)


# TestTwoRegionRunModel
class TestTwoRegionRunModel:
    """Verifies regional aggregates and a non-trivial trade balance when two regions trade."""

    def test_regional_gdp_sums_to_total_gdp(self, two_region_model: InputOutputModel) -> None:
        """Checks that gdp_regional sums to gdp at every period."""
        result = two_region_model.run_model()
        np.testing.assert_allclose(
            result["gdp_regional"].sum(axis=0),
            result["gdp"],
            rtol=1e-6,
        )

    def test_trade_balance_sums_to_zero_and_is_non_trivial(
        self, two_region_model: InputOutputModel
    ) -> None:
        """Checks that trade balances sum to zero across regions and are non-zero at t=0."""
        result = two_region_model.run_model()
        tb = result["trade_balance"]  # shape (2, TT)
        np.testing.assert_allclose(tb.sum(axis=0), 0., atol=1e-8)
        assert abs(tb[0, 0]) > 1.0

    def test_validate_passes_for_two_region_model(
        self, two_region_model: InputOutputModel
    ) -> None:
        """Checks that ``_validate_run`` completes without error on a two-region result."""
        result = two_region_model.run_model(validate=True)
        assert len(result) > 0


# TestEndogenousInvestment
class TestEndogenousInvestment:
    """Verifies the savings-driven and accelerator closures and the deprecated "keynesian" alias."""

    def test_savings_driven_closure_dampens_consumption_shock(self) -> None:
        """A consumption cut raises savings and hence investment: GDP above fixed at t=4 and t=5."""
        m_fixed = _closure_model(_make_two_region_data_dict(), "fixed")
        m_sd    = _closure_model(_make_two_region_data_dict(), "savings_driven")
        for m in (m_fixed, m_sd):
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        res_fixed = m_fixed.run_model()
        res_sd    = m_sd.run_model()

        # t=3 is identical (savings enter with a lag); afterwards investment rises.
        assert res_sd["gdp"][3] == pytest.approx(res_fixed["gdp"][3], rel=1e-12)
        for t in (4, 5):
            assert res_sd["gdp"][t] > res_fixed["gdp"][t]
            assert (res_sd["realised_investment"][:, t].sum()
                    > res_fixed["realised_investment"][:, t].sum())

    def test_accelerator_closure_amplifies_consumption_shock(self) -> None:
        """Investment follows lagged GDP down: accelerator GDP below fixed at t=4 and t=5."""
        m_fixed = _closure_model(_make_two_region_data_dict(), "fixed")
        m_acc   = _closure_model(_make_two_region_data_dict(), "accelerator")
        for m in (m_fixed, m_acc):
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        res_fixed = m_fixed.run_model()
        res_acc   = m_acc.run_model()
        for t in (4, 5):
            assert res_acc["gdp"][t] < res_fixed["gdp"][t]

    def test_savings_driven_closure_carries_exogenous_investment_deviation(self) -> None:
        """A -2% fd_investment_ deviation at an unshocked t=5 is delivered in full."""
        m_base = _closure_model(_make_two_region_data_dict())
        m_dev  = _closure_model(_make_two_region_data_dict())
        delta = -0.02 * m_dev.fd_investment_[:, 5]
        m_dev.fd_investment_[:, 5] += delta

        res_base = m_base.run_model()
        res_dev  = m_dev.run_model()

        gained = (res_dev["realised_investment"][:, 5]
                  - res_base["realised_investment"][:, 5])
        np.testing.assert_allclose(gained, delta, rtol=1e-9, atol=1e-12)

    @pytest.mark.parametrize("closure", ["savings_driven", "accelerator"])
    def test_endogenous_closure_without_shock_is_stationary(self, closure: str) -> None:
        """Without shocks, GDP stays at its base-year level to 1e-12."""
        m = _closure_model(_make_two_region_data_dict(), closure)
        result = m.run_model()
        np.testing.assert_allclose(result["gdp"], result["gdp"][0], rtol=1e-12)

    def test_keynesian_alias_warns_and_maps_to_savings_driven(self) -> None:
        """investment_closure="keynesian" raises a FutureWarning and becomes "savings_driven"."""
        with pytest.warns(FutureWarning, match="savings_driven"):
            config = ModelConfig(n_periods=20, investment_closure="keynesian")
        assert config.investment_closure == "savings_driven"
        m_alias = InputOutputModel(
            n_periods=20, time_frequency="quarterly", config=config,
            _data_dict=_make_two_region_data_dict(),
        )
        m_new = _closure_model(_make_two_region_data_dict(), "savings_driven")
        assert m_alias.investment_closure == "savings_driven"
        for m in (m_alias, m_new):
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)
        np.testing.assert_array_equal(m_alias.run_model()["gdp"], m_new.run_model()["gdp"])


# TestBuildPriceInverses
class TestBuildPriceInverses:
    """Verifies ``_build_price_inverses`` output shapes and its ``ValueError`` on singular input."""

    def test_returns_correct_shape_and_diagonal(self) -> None:
        """Checks that both Leontief inverses have shape (N, N) with diagonal entries >= 1."""
        config = ModelConfig(n_periods=5, time_frequency="quarterly")
        m = InputOutputModel(
            n_periods=5,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )
        m.price_passthrough_pos = 0.5
        m.price_passthrough_neg = 0.5

        L_pos, L_neg = m._build_price_inverses(m.A)

        assert L_pos.shape == (m.N, m.N)
        assert L_neg.shape == (m.N, m.N)
        # Network cost-push ensures diagonal >= 1.
        assert np.all(np.diag(L_pos) >= 1.0 - 1e-10)

    def test_singular_matrix_raises_value_error(self) -> None:
        """Checks that a singular (I - A) raises ValueError with a match on 'invertible'."""
        config = ModelConfig(n_periods=5, time_frequency="quarterly")
        m = InputOutputModel(
            n_periods=5,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )
        m.price_passthrough_pos = 1.0
        m.price_passthrough_neg = 1.0
        # Column sums of A_bad are all 1.0, so (I - A_bad) is singular.
        A_bad = np.array(
            [[0.5, 0.5, 0.5],
             [0.5, 0.5, 0.5],
             [0.,  0.,  0.]],
            dtype=np.float64,
        )
        with pytest.raises(ValueError, match="invertible"):
            m._build_price_inverses(A_bad)


# TestFixedInvestmentClosure
class TestFixedInvestmentClosure:
    """Verifies fixed-closure investment is stable and bounds accelerator GDP from above."""

    def test_fixed_closure_has_higher_gdp_than_accelerator_at_all_shocked_periods(
        self,
    ) -> None:
        """Fixed-closure GDP is at least accelerator GDP at every period in the shocked window."""
        m_fixed = _closure_model(_make_two_region_data_dict(), "fixed")
        m_acc   = _closure_model(_make_two_region_data_dict(), "accelerator")

        for m in (m_fixed, m_acc):
            m.apply_consumption_shock(start=3, duration=3, intensity=0.3)

        res_fixed = m_fixed.run_model()
        res_acc   = m_acc.run_model()

        for t in range(3, 6):
            assert res_fixed["gdp"][t] >= res_acc["gdp"][t], (
                f"Fixed >= accelerator GDP at t={t}."
            )

    def test_fixed_closure_stable_without_shocks(self) -> None:
        """With no shock, GDP stays within 5 per cent of base year at every period."""
        m = _closure_model(_make_two_region_data_dict(), "fixed")
        result = m.run_model()
        gdp_base = result["gdp"][0]
        for t in range(1, m.TT):
            assert result["gdp"][t] >= gdp_base * 0.95, (
                f"GDP at t={t} below 95 per cent of base."
            )
            assert result["gdp"][t] <= gdp_base * 1.05, (
                f"GDP at t={t} above 105 per cent of base."
            )


# TestSavingsDrivenInvestmentParameters
class TestSavingsDrivenInvestmentParameters:
    """Verifies each investment parameter moves the savings-driven response as predicted."""

    def _build_savings_driven(
        self,
        adj_speed: float = 1.0,
        ema: float = 1.0,
        growth_cap: float | None = None,
        n_periods: int = 20,
    ) -> InputOutputModel:
        """Return a savings-driven InputOutputModel with the given adjustment parameters."""
        config = ModelConfig(
            n_periods=n_periods,
            time_frequency="quarterly",
            investment_closure="savings_driven",
            investment_adj_speed=adj_speed,
            investment_savings_ema=ema,
            investment_scale_growth_cap=growth_cap,
        )
        return InputOutputModel(
            n_periods=n_periods,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )

    def test_slower_adj_speed_gives_smaller_first_investment_response(self) -> None:
        """At t=4, the first period lagged savings reach, alpha=0.5 delivers half the rise."""
        m_fast = self._build_savings_driven(adj_speed=1.0)
        m_slow = self._build_savings_driven(adj_speed=0.5)

        for m in (m_fast, m_slow):
            m.apply_consumption_shock(start=3, duration=5, intensity=0.3)

        res_fast = m_fast.run_model()
        res_slow = m_slow.run_model()

        inv_base = float(np.sum(m_fast.inv_agg_base))
        rise_fast = res_fast["realised_investment"][:, 4].sum() - inv_base
        rise_slow = res_slow["realised_investment"][:, 4].sum() - inv_base
        assert rise_fast > rise_slow > 0
        assert rise_slow == pytest.approx(0.5 * rise_fast, rel=1e-9)
        assert res_slow["gdp"][4] < res_fast["gdp"][4]

    def test_ema_smoothing_reduces_immediate_investment_response(self) -> None:
        """EMA weight 0.5 halves the investment rise at t=2, the first period after a t=1 shock."""
        m_no_smooth = self._build_savings_driven(ema=1.0)
        m_smooth    = self._build_savings_driven(ema=0.5)

        for m in (m_no_smooth, m_smooth):
            m.apply_consumption_shock(start=1, duration=8, intensity=0.3)

        res_no_smooth = m_no_smooth.run_model()
        res_smooth    = m_smooth.run_model()

        inv_base = float(np.sum(m_smooth.inv_agg_base))
        rise_no_smooth = res_no_smooth["realised_investment"][:, 2].sum() - inv_base
        rise_smooth    = res_smooth["realised_investment"][:, 2].sum() - inv_base
        assert rise_no_smooth > rise_smooth > 0
        assert rise_smooth == pytest.approx(0.5 * rise_no_smooth, rel=1e-9)
        assert res_smooth["gdp"][2] < res_no_smooth["gdp"][2]

    def test_growth_cap_slows_investment_recovery(self) -> None:
        """A binding growth cap limits the savings-driven investment rise: GDP lower at t=7..11."""
        m_capped   = self._build_savings_driven(growth_cap=0.02, n_periods=25)
        m_uncapped = self._build_savings_driven(growth_cap=None,  n_periods=25)

        for m in (m_capped, m_uncapped):
            m.apply_consumption_shock(start=2, duration=5, intensity=0.4)

        res_capped   = m_capped.run_model()
        res_uncapped = m_uncapped.run_model()

        assert res_capped["gdp"][7:12].mean() < res_uncapped["gdp"][7:12].mean(), (
            "Capped model should show lower GDP over t=7..11."
        )

    def test_growth_cap_binds_the_endogenous_scale_only(self) -> None:
        """A period on the growth cap still delivers an fd_investment_ deviation in full."""
        m_base = self._build_savings_driven(growth_cap=0.02, n_periods=25)
        m_dev  = self._build_savings_driven(growth_cap=0.02, n_periods=25)

        for m in (m_base, m_dev):
            m.apply_consumption_shock(start=2, duration=5, intensity=0.4)
        delta = 0.02 * m_dev.fd_investment_[:, 5]
        m_dev.fd_investment_[:, 5] += delta

        res_base = m_base.run_model()
        res_dev  = m_dev.run_model()

        inv_base = np.sum(m_base.inv_agg_base)
        scale = res_base["realised_investment"].sum(axis=0) / inv_base
        assert np.isclose(scale[5] - scale[4], 0.02, rtol=1e-9), (
            "Growth cap should bind at t=5 in the recovery window."
        )

        gained = (res_dev["realised_investment"][:, 5]
                  - res_base["realised_investment"][:, 5])
        assert np.allclose(gained, delta, rtol=1e-6, atol=1e-9), (
            "The cap should bind the endogenous scale alone, leaving the "
            "exogenous deviation whole."
        )


# TestPerRegionClosureMode
class TestPerRegionClosureMode:
    """Verifies per-region household closure modes act on each region independently."""

    def _build_mixed_closure_model(self) -> InputOutputModel:
        """Return a 2-region InputOutputModel with region 0 frozen and region 1 return_to_base."""
        config = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            n_regions=2,
            household_closure_mode=["frozen", "return_to_base"],
        )
        return InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )

    def test_model_accepts_per_region_closure_mode_list(self) -> None:
        """Checks that household_closure_mode_r matches the list supplied to ModelConfig."""
        m = self._build_mixed_closure_model()
        assert m.household_closure_mode_r == ["frozen", "return_to_base"]

    def test_frozen_region_consumption_stays_flat(self) -> None:
        """Region 0 (frozen) keeps consumption at base-year level in the shock window t=3..6."""
        m = self._build_mixed_closure_model()
        m.apply_consumption_shock(start=3, duration=4, intensity=0.4, region=1)
        result = m.run_model()
        c_r0_shock = result["consumption_by_hh_region"][0, 3:7]
        np.testing.assert_allclose(c_r0_shock, result["consumption_by_hh_region"][0, 0], rtol=1e-6)

    def test_return_to_base_region_responds_to_shock(self) -> None:
        """Region 1 (return_to_base) shows lower consumption at t=4 than at t=0."""
        m = self._build_mixed_closure_model()
        m.apply_consumption_shock(start=3, duration=4, intensity=0.4, region=1)
        result = m.run_model()
        assert result["consumption_by_hh_region"][1, 4] < result["consumption_by_hh_region"][1, 0], (
            "Region 1 consumption at t=4 should be below t=0."
        )


# TestGovernmentElasticity
class TestGovernmentElasticity:
    """Verifies gov_income_elasticity amplifies shocks through government spending."""

    def test_positive_elasticity_amplifies_consumption_shock(self) -> None:
        """Positive government income elasticity lowers GDP during a consumption shock."""
        data_dict = _make_two_region_data_dict()

        config_elastic = ModelConfig(
            n_periods=20,
            time_frequency="quarterly",
            gov_income_elasticity=0.5,
        )
        m_elastic = InputOutputModel(
            n_periods=20,
            time_frequency="quarterly",
            config=config_elastic,
            _data_dict=data_dict,
        )

        config_inelastic = ModelConfig(
            n_periods=20,
            time_frequency="quarterly",
            gov_income_elasticity=0.0,
        )
        m_inelastic = InputOutputModel(
            n_periods=20,
            time_frequency="quarterly",
            config=config_inelastic,
            _data_dict=data_dict,
        )

        for m in (m_elastic, m_inelastic):
            m.apply_consumption_shock(start=3, duration=4, intensity=0.35)

        res_elastic   = m_elastic.run_model()
        res_inelastic = m_inelastic.run_model()

        assert res_elastic["gdp"][5] < res_inelastic["gdp"][5], (
            "Elastic government spending should amplify the GDP loss at t=5."
        )

    def test_zero_elasticity_holds_government_spending_flat(self) -> None:
        """Zero-elasticity GDP is at least elastic-model GDP at every shocked period."""
        data_dict = _make_two_region_data_dict()

        config_elastic = ModelConfig(
            n_periods=20,
            time_frequency="quarterly",
            gov_income_elasticity=0.5,
        )
        m_elastic = InputOutputModel(
            n_periods=20,
            time_frequency="quarterly",
            config=config_elastic,
            _data_dict=data_dict,
        )

        config_inelastic = ModelConfig(
            n_periods=20,
            time_frequency="quarterly",
            gov_income_elasticity=0.0,
        )
        m_inelastic = InputOutputModel(
            n_periods=20,
            time_frequency="quarterly",
            config=config_inelastic,
            _data_dict=data_dict,
        )

        for m in (m_elastic, m_inelastic):
            m.apply_consumption_shock(start=3, duration=4, intensity=0.35)

        res_elastic   = m_elastic.run_model()
        res_inelastic = m_inelastic.run_model()

        for t in range(3, 7):
            assert res_inelastic["gdp"][t] >= res_elastic["gdp"][t], (
                f"Zero-elasticity GDP should be >= elastic GDP at shocked period t={t}."
            )


# TestGovernmentElasticityExpansion
class TestGovernmentElasticityExpansion:
    """Verifies gov_income_elasticity raises spending when income sits above the base level."""

    def test_positive_elasticity_boosts_gdp_in_expansion(self) -> None:
        """With base_gov_income_total cut 20 per cent, the elastic model has higher GDP at t=5."""
        data_dict = _make_two_region_data_dict()

        config_elastic = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            gov_income_elasticity=0.5,
        )
        m_elastic = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config_elastic,
            _data_dict=data_dict,
        )

        config_inelastic = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            gov_income_elasticity=0.0,
        )
        m_inelastic = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config_inelastic,
            _data_dict=data_dict,
        )

        m_elastic.base_gov_income_total *= 0.8

        res_elastic   = m_elastic.run_model()
        res_inelastic = m_inelastic.run_model()

        assert res_elastic["gdp"][5] > res_inelastic["gdp"][5], (
            "Elastic model should record higher GDP than zero-elasticity at t=5."
        )

    def test_government_elasticity_symmetric_around_base(self) -> None:
        """With no shock and unpatched base, GDP stays within 5 per cent at every t in 1..9."""
        data_dict = _make_two_region_data_dict()

        config = ModelConfig(
            n_periods=10,
            time_frequency="quarterly",
            gov_income_elasticity=0.5,
        )
        m_elastic = InputOutputModel(
            n_periods=10,
            time_frequency="quarterly",
            config=config,
            _data_dict=data_dict,
        )

        result = m_elastic.run_model()

        gdp_base = result["gdp"][0]
        for t in range(1, 10):
            ratio = abs(result["gdp"][t] - gdp_base) / gdp_base
            assert ratio < 0.05, (
                f"GDP at t={t} deviates by {ratio:.4f} from base year, exceeding 5 per cent."
            )


# TestPricePassThrough
class TestPricePassThrough:
    """Verifies cost shocks raise the price index and deflation reduces consumption."""

    def test_cost_shock_raises_price_index(self) -> None:
        """A cost shock on sector A raises some price index above one in the shock window."""
        data_dict = _make_two_region_data_dict()

        config = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            price_passthrough_enabled=True,
            price_passthrough_pos=0.8,
            price_passthrough_neg=0.4,
        )
        m = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config,
            _data_dict=data_dict,
        )
        m.apply_price_cost_shock("A", time_period=3, delta_cost=0.5, duration=6)

        result = m.run_model()

        assert result["price_index"][:, 5].max() > 1.0, (
            "A cost shock on sector A should raise at least one price index above 1.0."
        )

    def test_higher_passthrough_pos_produces_larger_price_response(self) -> None:
        """Higher price_passthrough_pos amplifies the price response to a positive cost shock."""
        data_dict = _make_two_region_data_dict()

        config_high = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            price_passthrough_enabled=True,
            price_passthrough_pos=0.9,
            price_passthrough_neg=0.3,
        )
        m_high = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config_high,
            _data_dict=data_dict,
        )

        config_low = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            price_passthrough_enabled=True,
            price_passthrough_pos=0.3,
            price_passthrough_neg=0.3,
        )
        m_low = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config_low,
            _data_dict=data_dict,
        )

        for m in (m_high, m_low):
            m.apply_price_cost_shock("A", time_period=3, delta_cost=0.5, duration=6)

        result_high = m_high.run_model()
        result_low  = m_low.run_model()

        assert result_high["price_index"][:, 5].sum() > result_low["price_index"][:, 5].sum(), (
            "Higher passthrough_pos should produce a larger total price index at t=5."
        )

    def test_price_deflation_reduces_household_consumption(self) -> None:
        """Deflating household income by the price index reduces consumption under a cost shock."""
        data_dict = _make_two_region_data_dict()

        config_deflate = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            price_passthrough_enabled=True,
            price_passthrough_pos=0.8,
            price_passthrough_neg=0.4,
            price_deflate_household_income=True,
        )
        m_deflate = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config_deflate,
            _data_dict=data_dict,
        )

        config_nodeflate = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            price_passthrough_enabled=True,
            price_passthrough_pos=0.8,
            price_passthrough_neg=0.4,
            price_deflate_household_income=False,
        )
        m_nodeflate = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config_nodeflate,
            _data_dict=data_dict,
        )

        for m in (m_deflate, m_nodeflate):
            m.apply_price_cost_shock("A", time_period=3, delta_cost=0.5, duration=6)

        res_deflate   = m_deflate.run_model()
        res_nodeflate = m_nodeflate.run_model()

        assert res_deflate["consumption_by_hh_region"].sum() < res_nodeflate["consumption_by_hh_region"].sum(), (
            "Price deflation should reduce total consumption relative to the non-deflated path."
        )


# TestPerRegionIncomeTax
class TestPerRegionIncomeTax:
    """Verifies that per-region income tax rates are stored and applied correctly."""

    def test_per_region_income_tax_rates_are_stored_correctly(self) -> None:
        """Checks that income_tax_rate_r stores each region's tax rate as supplied."""
        config = ModelConfig(
            n_periods=10,
            time_frequency="quarterly",
            n_regions=2,
            income_tax_rate=[0.0, 0.2],
        )
        m = InputOutputModel(
            n_periods=10,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )

        assert float(m.income_tax_rate_r[0]) == 0.0
        assert abs(float(m.income_tax_rate_r[1]) - 0.2) < 1e-12

    def test_taxed_region_consumption_falls_below_base_year(self) -> None:
        """Under "shift" region 1, taxed at 20 per cent from t=1, consumes less at t=3 than t=0."""
        config = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            n_regions=2,
            income_tax_rate=[0.0, 0.2],
            household_rate_mode="shift",
        )
        m = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )

        result = m.run_model()

        assert result["consumption_by_hh_region"][1, 3] < result["consumption_by_hh_region"][1, 0], (
            "Region 1 after-tax income should reduce consumption below base year at t=3."
        )

    def test_taxed_region_consumption_stays_at_base_year_in_benchmark_mode(self) -> None:
        """Under the default benchmark mode the 20 per cent tax holds in the base year."""
        config = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            n_regions=2,
            income_tax_rate=[0.0, 0.2],
        )
        m = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )

        result = m.run_model()

        c = result["consumption_by_hh_region"]
        np.testing.assert_allclose(c, c[:, [0]] * np.ones_like(c), rtol=1e-12)
        assert result["income_tax_regional"][1, 0] > 0.0

    def test_zero_tax_region_remains_near_base_year(self) -> None:
        """Region 0, untaxed and unshocked, keeps consumption within 5 per cent of base at t=3."""
        config = ModelConfig(
            n_periods=15,
            time_frequency="quarterly",
            n_regions=2,
            income_tax_rate=[0.0, 0.2],
        )
        m = InputOutputModel(
            n_periods=15,
            time_frequency="quarterly",
            config=config,
            _data_dict=_make_two_region_data_dict(),
        )

        result = m.run_model()

        base = result["consumption_by_hh_region"][0, 0]
        deviation = abs(result["consumption_by_hh_region"][0, 3] - base) / base
        assert deviation < 0.05, (
            f"Region 0 consumption at t=3 deviates by {deviation:.4f} from base year."
        )


# Rest-of-world region selection (ModelConfig.row_region)
def _row_select_model(data: dict, n_periods: int = 12, **kwargs) -> InputOutputModel:
    """Return a quarterly model on data with the given config options."""
    config = ModelConfig(n_periods=n_periods, time_frequency="quarterly", **kwargs)
    return InputOutputModel(
        n_periods=n_periods, time_frequency="quarterly", config=config, _data_dict=data,
    )


class TestRowRegionSelection:
    """row_region picks the rest-of-world region explicitly, by label or index, or disables it."""

    def test_auto_uses_row_label(self, row_data_dict: dict, caplog) -> None:
        """Auto picks the region labelled 'RoW' without a fallback message."""
        with caplog.at_level("INFO", logger="pyMacroIO.model"):
            m = _row_select_model(row_data_dict)
        assert m.row_region_idx == 1
        np.testing.assert_array_equal(m.J_named, [0, 1])
        np.testing.assert_array_equal(m.good_to_row_idx, [2, 3, 2, 3])
        assert "last region" not in caplog.text

    def test_auto_fallback_silent_without_row_options(self, bilateral_data_dict, caplog) -> None:
        """The last-region fallback logs nothing when no RoW-dependent option is on."""
        with caplog.at_level("INFO", logger="pyMacroIO.model"):
            m = _row_select_model(bilateral_data_dict)
        assert m.row_region_idx == 1
        assert "last region" not in caplog.text

    @pytest.mark.parametrize("option", ["import_flexibility", "row_supply_cap", "export_pull"])
    def test_auto_fallback_warns_with_row_options(
        self, bilateral_data_dict: dict, caplog, option: str
    ) -> None:
        """The last-region fallback logs a WARNING when a RoW-dependent option is on."""
        with caplog.at_level("INFO", logger="pyMacroIO.model"):
            _row_select_model(bilateral_data_dict, **{option: 0.3})
        msgs = [r for r in caplog.records if "last region" in r.getMessage()]
        assert len(msgs) == 1 and msgs[0].levelname == "WARNING"
        assert option in msgs[0].getMessage()

    def test_supplement_helpers_warn_once_on_fallback(self, bilateral_data_dict: dict, caplog) -> None:
        """Supplement helpers warn once per model when relying on a fallback-chosen RoW."""
        m = _row_select_model(bilateral_data_dict, import_flexibility=0.5)
        with caplog.at_level("WARNING", logger="pyMacroIO.model"):
            m.apply_import_supplement_cap("R1:gas", 2, 1.0)
            m.set_supplement_sources("R0:gas", ["R1:gas"])
            m.apply_import_supplement_cap("R1:gas", 3, 1.0)
        msgs = [r for r in caplog.records if "last-region fallback" in r.getMessage()]
        assert len(msgs) == 1

    def test_supplement_helpers_silent_with_explicit_row(self, bilateral_data_dict: dict, caplog) -> None:
        """An explicitly chosen RoW region does not trigger the fallback warning."""
        m = _row_select_model(bilateral_data_dict, import_flexibility=0.5, row_region="R1")
        with caplog.at_level("INFO", logger="pyMacroIO.model"):
            m.apply_import_supplement_cap("R1:gas", 2, 1.0)
            m.set_supplement_sources("R0:gas", ["R1:gas"])
        assert "fallback" not in caplog.text

    @pytest.mark.parametrize("spec", ["r0", "R0", 0])
    def test_explicit_non_last_region(self, bilateral_data_dict: dict, spec) -> None:
        """A label (case-insensitive) or index selects a non-last region as RoW."""
        m = _row_select_model(bilateral_data_dict, row_region=spec)
        assert m.row_region_idx == 0
        np.testing.assert_array_equal(m.J_named, [2, 3])
        np.testing.assert_array_equal(m.good_to_row_idx, [0, 1, 0, 1])

    def test_explicit_label_overrides_row_label(self, row_data_dict: dict) -> None:
        """An explicit label wins over a region labelled 'RoW'."""
        m = _row_select_model(row_data_dict, row_region="domestic")
        assert m.row_region_idx == 0
        np.testing.assert_array_equal(m.J_named, [2, 3])

    def test_explicit_row_changes_export_pull(self, bilateral_data_dict: dict) -> None:
        """Choosing the other region as RoW changes an export-pull run."""
        def gdp(**kw):
            m = _row_select_model(bilateral_data_dict, export_pull=0.5, **kw)
            m.apply_consumption_shock(2, 3, 0.3, region=None)
            return m.run_model()["gdp"]
        np.testing.assert_array_equal(gdp(), gdp(row_region="R1"))
        assert not np.allclose(gdp(), gdp(row_region="R0"))

    def test_none_disables_row(self, bilateral_data_dict: dict) -> None:
        """row_region=None leaves no RoW region and no sector mapping."""
        m = _row_select_model(bilateral_data_dict, row_region=None)
        assert m.row_region_idx is None
        assert len(m.J_named) == 0
        assert np.all(m.good_to_row_idx == -1)

    @pytest.mark.parametrize("fixture", ["bilateral_data_dict", "two_region_data_dict"])
    def test_none_matches_default_run(self, request, fixture: str) -> None:
        """On a default-config run, row_region=None reproduces the default results exactly."""
        data = request.getfixturevalue(fixture)
        base = _row_select_model(data).run_model()
        none_model = _row_select_model(data, row_region=None)
        none = none_model.run_model(validate=True)
        assert set(base) == set(none)
        n_arrays = 0
        for key, val in base.items():
            if isinstance(val, np.ndarray) and val.dtype.kind in "fiub":
                np.testing.assert_array_equal(none[key], val, err_msg=key)
                n_arrays += 1
        assert n_arrays > 10

    def test_none_with_import_flexibility_runs(self, bilateral_data_dict: dict) -> None:
        """import_flexibility without RoW keeps working via the unsourced supplement."""
        m = _row_select_model(bilateral_data_dict, row_region=None, import_flexibility=0.5)
        m.apply_input_availability_shock("R0:gas", 2, 0.5)
        result = m.run_model()
        assert np.all(np.isfinite(result["gdp"]))
        assert np.all(result["row_export_supplement"] == 0.0)

    @pytest.mark.parametrize("option", ["export_pull", "row_supply_cap"])
    def test_none_with_row_option_raises(self, bilateral_data_dict: dict, option: str) -> None:
        """export_pull or row_supply_cap with no RoW region fails at construction."""
        with pytest.raises(ValueError, match=option):
            _row_select_model(bilateral_data_dict, row_region=None, **{option: 0.2})

    def test_single_region_unchanged(self, minimal_data_dict: dict) -> None:
        """With one region "auto" and None change nothing; an explicit label or index raises."""
        m = _row_select_model(minimal_data_dict, row_region=None, export_pull=0.2)
        assert m.row_region_idx is None
        m2 = _row_select_model(minimal_data_dict, row_region="auto")
        assert m2.row_region_idx is None
        np.testing.assert_array_equal(m.run_model()["gdp"], m2.run_model()["gdp"])
        for spec in ("nowhere", "R0", 0):
            with pytest.raises(ValueError, match="needs more than one region"):
                _row_select_model(minimal_data_dict, row_region=spec)

    @pytest.mark.parametrize("spec", ["R2", "nowhere", 2, -1])
    def test_invalid_label_or_index_raises(self, bilateral_data_dict: dict, spec) -> None:
        """An unknown label or out-of-range index raises, listing the region labels."""
        with pytest.raises(ValueError, match=r"\['R0', 'R1'\]"):
            _row_select_model(bilateral_data_dict, row_region=spec)

    @pytest.mark.parametrize("spec", [1.0, True, ["R0"]])
    def test_invalid_type_rejected_by_config(self, spec) -> None:
        """A non-str, non-int, non-None row_region is rejected by ModelConfig."""
        with pytest.raises(ValueError, match="row_region"):
            ModelConfig(row_region=spec)

    def test_clone_carries_row_region(self) -> None:
        """clone() keeps row_region."""
        assert ModelConfig(row_region="R0").clone().row_region == "R0"
        assert ModelConfig(row_region=None).clone().row_region is None
