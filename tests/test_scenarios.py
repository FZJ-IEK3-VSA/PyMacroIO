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
