"""Tests for running ScenarioManager and the shock runners on an in-memory data dictionary."""

from __future__ import annotations

import copy
import pickle
from unittest import mock

import numpy as np
import pytest

import pyMacroIO.shocks as shocks
from pyMacroIO.config import ModelConfig
from pyMacroIO.model import InputOutputModel
from pyMacroIO.scenarios import Scenario, ScenarioManager
from pyMacroIO.shocks import (
    run_consumption_shock_scenario,
    run_input_availability_shock_scenario,
)


def _config() -> ModelConfig:
    """Return a short quarterly Leontief configuration."""
    return ModelConfig(n_periods=8, time_frequency="quarterly", prod_function="leontief")


def _direct_run(data: dict) -> dict:
    """Run the model directly on a copy of the data dictionary."""
    config = _config()
    model = InputOutputModel(
        n_periods=config.n_periods,
        time_frequency=config.time_frequency,
        config=config,
        _data_dict=copy.deepcopy(data),
    )
    return model.run_model()


# ScenarioManager on a data dictionary
class TestScenarioManagerDataDict:
    """ScenarioManager with data_dict runs on that table and keeps it isolated."""

    def test_baseline_equals_direct_run(self, wide_data: dict) -> None:
        """The baseline on a data dictionary equals a direct model run on it."""
        baseline = ScenarioManager(_config(), data_dict=wide_data).run_baseline()
        direct = _direct_run(wide_data)
        np.testing.assert_allclose(baseline.results["gdp"], direct["gdp"], rtol=1e-12)
        np.testing.assert_allclose(
            baseline.results["gross_output"], direct["gross_output"], rtol=1e-12
        )

    def test_caller_dict_is_not_mutated_or_shared(self, wide_data: dict) -> None:
        """The manager works on its own copy; later changes to the caller's dict have no effect."""
        data = copy.deepcopy(wide_data)
        manager = ScenarioManager(_config(), data_dict=data)
        first = manager.run_baseline().results["gdp"].copy()
        data["Z0"] *= 3.0
        second = manager.run_baseline(force=True).results["gdp"]
        np.testing.assert_allclose(second, first, rtol=1e-12)

    def test_model_mutation_does_not_leak(self, wide_data: dict) -> None:
        """Changing one model's arrays in place does not alter the next model's data."""
        manager = ScenarioManager(_config(), data_dict=wide_data)
        run = manager.run_baseline()
        first = run.results["gdp"].copy()
        run.model.Z0[:] = 0.0
        run.model.cons_vec_r[:] = 0.0
        second = manager.run_baseline(force=True).results["gdp"]
        np.testing.assert_allclose(second, first, rtol=1e-12)

    def test_run_scenario_uses_the_dict(self, wide_data: dict) -> None:
        """Scenario and baseline both run on the supplied table."""
        manager = ScenarioManager(_config(), data_dict=wide_data)
        scenario = Scenario(
            name="shock",
            description="consumption shock",
            config=manager.base_config.clone(),
            shocks=[lambda model: model.apply_consumption_shock(2, 2, 0.2, region=None)],
        )
        scenario_run, baseline_run = manager.run_scenario(scenario)
        assert scenario_run.model.N == 12
        assert baseline_run.model.N == 12
        assert scenario_run.results["gdp"].min() < baseline_run.results["gdp"].min()

    def test_default_path_builds_model_without_data_dict(self) -> None:
        """Without data_dict the model is constructed exactly as before."""
        manager = ScenarioManager(_config())
        with mock.patch("pyMacroIO.model.InputOutputModel") as patched:
            manager._instantiate_model(manager.base_config.clone())
        assert patched.call_count == 1
        assert "_data_dict" not in patched.call_args.kwargs
        assert set(patched.call_args.kwargs) == {"n_periods", "time_frequency", "config"}


# Shock runners on a supplied dataset
class TestRunnersWithData:
    """The run_* helpers accept an optional dataset and are unchanged without it."""

    def test_consumption_runner_on_dict(self, wide_data: dict) -> None:
        """The consumption-shock runner runs on a supplied data dictionary."""
        scenario_run, baseline_run = run_consumption_shock_scenario(data=wide_data)
        assert scenario_run.model.N == 12
        assert baseline_run.model.N == 12
        assert np.all(np.isfinite(scenario_run.results["gdp"]))
        assert scenario_run.results["gdp"].min() < baseline_run.results["gdp"].min()

    def test_input_availability_runner_on_dict(self, wide_data: dict) -> None:
        """The input-availability runner runs on a supplied data dictionary."""
        scenario_run, baseline_run = run_input_availability_shock_scenario(data=wide_data)
        assert scenario_run.model.N == 12
        assert np.all(np.isfinite(scenario_run.results["gdp"]))
        assert baseline_run.model.sector_labels[0] == "R0:s0"

    def test_runner_on_pickle_path(self, wide_data: dict, tmp_path) -> None:
        """A path to a pickle is used as the dataset."""
        path = tmp_path / "wide.pkl"
        with open(path, "wb") as fh:
            pickle.dump(wide_data, fh)
        scenario_run, _ = run_consumption_shock_scenario(data=path)
        assert scenario_run.model.N == 12

    def test_runner_does_not_mutate_dict(self, wide_data: dict) -> None:
        """The supplied data dictionary is left unchanged."""
        before = copy.deepcopy(wide_data)
        run_consumption_shock_scenario(data=wide_data)
        for key, value in before.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(wide_data[key], value)

    @pytest.mark.parametrize("runner", [
        run_consumption_shock_scenario,
        run_input_availability_shock_scenario,
    ])
    def test_default_builds_manager_as_before(self, runner) -> None:
        """Without data the manager is built from the config alone."""
        class _Stop(Exception):
            pass

        with mock.patch.object(shocks, "ScenarioManager", side_effect=_Stop) as patched:
            with pytest.raises(_Stop):
                runner()
        assert patched.call_count == 1
        args, kwargs = patched.call_args
        assert len(args) == 1 and kwargs == {}
        assert args[0].data_path == ModelConfig().data_path


# Runner horizon and frequency keywords
class TestRunnerHorizon:
    """n_periods and time_frequency reach the model; defaults are unchanged."""

    @pytest.mark.parametrize("runner", [
        run_consumption_shock_scenario,
        run_input_availability_shock_scenario,
    ])
    def test_keywords_reach_model(self, runner, wide_data: dict) -> None:
        """The base runners build the model with the requested horizon and frequency."""
        scenario_run, baseline_run = runner(
            data=wide_data, n_periods=12, time_frequency="quarterly"
        )
        for run in (scenario_run, baseline_run):
            assert run.model.TT == 12
            assert run.model.time_frequency == "quarterly"
            assert run.results["gdp"].shape[-1] == 12
        assert scenario_run.results["gdp"].min() < baseline_run.results["gdp"].min()

    @pytest.mark.parametrize("runner", [
        run_consumption_shock_scenario,
        run_input_availability_shock_scenario,
    ])
    def test_defaults_match_explicit_daily_60(self, runner, wide_data: dict) -> None:
        """Defaults equal the former hard-coded SIMULATION_PERIODS daily run, bit for bit."""
        default_s, default_b = runner(data=wide_data)
        assert default_s.model.TT == shocks.SIMULATION_PERIODS
        assert default_s.model.time_frequency == "daily"
        extra = ({"inventory_days": shocks.INPUT_SHOCK_DEFAULT_INVENTORY_DAYS}
                 if runner is run_input_availability_shock_scenario else {})
        config = ModelConfig(n_periods=shocks.SIMULATION_PERIODS, time_frequency="daily",
                             prod_function="leontief", **extra)
        direct_b = ScenarioManager(config, data_dict=wide_data).run_baseline()
        for key, val in direct_b.results.items():
            if isinstance(val, np.ndarray) and val.dtype.kind in "fiub":
                np.testing.assert_array_equal(default_b.results[key], val, err_msg=key)

    @pytest.mark.parametrize("runner", [
        run_consumption_shock_scenario,
        run_input_availability_shock_scenario,
    ])
    @pytest.mark.parametrize("start,duration", [(-1, 2), (12, 1), (15, 2), (3, -1)])
    def test_shock_window_must_start_inside(self, runner, wide_data: dict, start, duration) -> None:
        """A window starting outside [0, n_periods) or with negative duration raises up front."""
        with pytest.raises(ValueError, match="shock window"):
            runner(data=wide_data, n_periods=12, start=start, duration=duration)

    @pytest.mark.parametrize("runner", [
        run_consumption_shock_scenario,
        run_input_availability_shock_scenario,
    ])
    @pytest.mark.parametrize("start,duration", [(10, 3), (2, 11)])
    def test_shock_window_cut_at_horizon(self, runner, wide_data: dict, start, duration) -> None:
        """A window running past the horizon is cut at the last period."""
        scen, _ = runner(data=wide_data, n_periods=12, start=start, duration=duration)
        cut, _ = runner(data=wide_data, n_periods=12, start=start, duration=12 - start)
        assert not np.allclose(scen.results["gdp"], scen.results["gdp"][0])
        for key, val in cut.results.items():
            if isinstance(val, np.ndarray) and val.dtype.kind in "fiub":
                np.testing.assert_array_equal(scen.results[key], val, err_msg=key)


class TestSweepRunners:
    """Smoke tests for the sweep runners on a small table and short horizon."""
    # The all-prod-function runners use klems_data_dict, the only fixture with l0_by_skill.

    KW = {"n_periods": 6, "time_frequency": "quarterly"}

    @staticmethod
    def _check_entry(entry: dict, n_periods: int) -> None:
        """Check one sweep entry's keys, frequency and horizon."""
        assert set(entry) == {"scenario_results", "baseline_results",
                              "uncertainty_data", "time_frequency"}
        assert entry["time_frequency"] == "quarterly"
        assert entry["scenario_results"]["gdp"].shape[-1] == n_periods
        assert "gdp" in entry["uncertainty_data"]

    @pytest.fixture(autouse=True)
    def _agg(self):
        """Use the Agg backend and close figures after each test."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        yield
        plt.close("all")

    def test_consumption_closure_sensitivity(self, wide_data: dict, tmp_path) -> None:
        """Consumption closure sweep returns one entry per requested mode and writes the plot."""
        out = tmp_path / "c_closure.png"
        res = shocks.run_consumption_shock_household_closure_sensitivity(
            closure_modes=["return_to_base", "frozen"], n_simulations=1,
            save_path=str(out), data=wide_data, **self.KW,
        )
        assert set(res) == {"return_to_base", "frozen"}
        for entry in res.values():
            self._check_entry(entry, 6)
        assert out.exists()

    def test_input_closure_sensitivity(self, wide_data: dict, tmp_path) -> None:
        """Input closure sweep returns an entry for the requested mode and writes the plot."""
        out = tmp_path / "i_closure.png"
        res = shocks.run_input_availability_shock_household_closure_sensitivity(
            closure_modes=["return_to_base"], n_simulations=1,
            save_path=str(out), data=wide_data, **self.KW,
        )
        assert set(res) == {"return_to_base"}
        self._check_entry(res["return_to_base"], 6)
        assert out.exists()

    def test_consumption_all_prod_functions(self, klems_data_dict: dict, tmp_path) -> None:
        """Consumption sweep covers all five production functions."""
        out = tmp_path / "c_prod.png"
        res = shocks.run_consumption_shock_all_prod_functions(
            n_simulations=1, save_path=str(out), data=klems_data_dict, **self.KW,
        )
        assert set(res) == {"leontief", "leontief.adapted", "linear", "ces", "klems"}
        for entry in res.values():
            self._check_entry(entry, 6)
        assert out.exists()

    def test_input_all_prod_functions(self, klems_data_dict: dict, tmp_path) -> None:
        """Input sweep covers all five production functions."""
        out = tmp_path / "i_prod.png"
        res = shocks.run_input_availability_shock_all_prod_functions(
            n_simulations=1, save_path=str(out), data=klems_data_dict, **self.KW,
        )
        assert set(res) == {"leontief", "leontief.adapted", "linear", "ces", "klems"}
        for entry in res.values():
            self._check_entry(entry, 6)
        assert out.exists()

    def test_sensitivity_panel(self, wide_data: dict, tmp_path) -> None:
        """The panel returns four cases on the requested horizon and writes the plot."""
        out = tmp_path / "panel.png"
        res = shocks.run_input_availability_sensitivity_panel(
            save_path=str(out), data=wide_data, **self.KW,
        )
        assert res["time_frequency"] == "quarterly"
        np.testing.assert_array_equal(res["time"], np.arange(6))
        assert len(res["cases"]) == 4
        for case in res["cases"]:
            assert case["output_change"].shape == (6,)
            assert np.all(np.isfinite(case["output_change"]))
        assert out.exists()

    def test_sweep_rejects_window_beyond_horizon(self, wide_data: dict) -> None:
        """Sweep runners reject a window starting past n_periods up front."""
        with pytest.raises(ValueError, match="shock window"):
            shocks.run_consumption_shock_all_prod_functions(
                start=6, duration=1, n_simulations=1, data=wide_data, **self.KW,
            )

    def test_sweep_cuts_window_at_horizon(self, klems_data_dict: dict) -> None:
        """A sweep window running past n_periods is cut at the last period."""
        res = shocks.run_consumption_shock_all_prod_functions(
            start=5, duration=3, n_simulations=1, data=klems_data_dict, **self.KW,
        )
        assert set(res) == {"leontief", "leontief.adapted", "linear", "ces", "klems"}
        scen, _ = run_consumption_shock_scenario(
            start=5, duration=1, data=klems_data_dict, **self.KW,
        )
        np.testing.assert_array_equal(res["leontief"]["scenario_results"]["gdp"], scen.results["gdp"])
