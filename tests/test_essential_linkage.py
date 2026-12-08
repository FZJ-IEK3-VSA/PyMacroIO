"""Tests for the forward-linkage option of the essential-input classification."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from pyMacroIO.config import ModelConfig
from pyMacroIO.model import InputOutputModel, estimate_essential_inputs_from_io_data

DATA = Path(__file__).resolve().parents[1] / "data" / "example_data.pkl"


@pytest.fixture(scope="module")
def example_model() -> InputOutputModel:
    """Return the 148-sector example under leontief.adapted."""
    with open(DATA, "rb") as fh:
        data = pickle.load(fh)
    cfg = ModelConfig(n_periods=4, time_frequency="quarterly", prod_function="leontief.adapted")
    return InputOutputModel(n_periods=4, time_frequency="quarterly", config=cfg, _data_dict=data)


def _other_mix(model: InputOutputModel) -> np.ndarray:
    """Gross output for the same A after a change in the composition of final demand."""
    # numpy raises spurious FPE flags in the vectorised matmul.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        final = model.x0 - model.A @ model.x0
    tilt = np.where(np.arange(model.N) % 2 == 0, 1.6, 0.6)
    return np.linalg.solve(np.eye(model.N) - model.A, np.maximum(final, 0.0) * tilt)


class TestForwardLinkageOption:
    """The classification depends on the output mix under ghosh and not under leontief."""

    def test_ghosh_depends_on_output_mix(self, example_model: InputOutputModel) -> None:
        """Same A, different output mix: the default Ghosh linkage reclassifies some cells."""
        m = example_model
        base = estimate_essential_inputs_from_io_data(m.A, x0=m.x0)
        other = estimate_essential_inputs_from_io_data(m.A, x0=_other_mix(m))
        assert np.array_equal(base, m.A_essential)
        assert int(np.sum(base != other)) > 0

    def test_leontief_is_a_property_of_technology(self, example_model: InputOutputModel) -> None:
        """Same A, different output mix: the Leontief linkage gives the same classification."""
        m = example_model
        base = estimate_essential_inputs_from_io_data(m.A, x0=m.x0, forward="leontief")
        other = estimate_essential_inputs_from_io_data(m.A, x0=_other_mix(m), forward="leontief")
        assert base.any()
        assert np.array_equal(base, other)

    def test_config_option_reaches_the_model(self, example_model: InputOutputModel) -> None:
        """essential_forward_linkage='leontief' sets A_essential from the Leontief linkage."""
        m = example_model
        cfg = ModelConfig(n_periods=4, time_frequency="quarterly", prod_function="leontief.adapted",
                          essential_forward_linkage="leontief")
        alt = InputOutputModel(n_periods=4, time_frequency="quarterly", config=cfg,
                               _data_dict=m._raw_data)
        expected = estimate_essential_inputs_from_io_data(m.A, x0=m.x0, forward="leontief")
        assert np.array_equal(alt.A_essential, expected)
        assert not np.array_equal(alt.A_essential, m.A_essential)

    def test_inactive_sectors_stay_out_of_the_essential_set(self) -> None:
        """A sector without output is essential to nobody under either linkage."""
        A = np.array([[0.1, 0.3, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, 0.0]])
        x0 = np.array([10.0, 8.0, 0.0])
        for forward in ("ghosh", "leontief"):
            ess = estimate_essential_inputs_from_io_data(A, x0=x0, forward=forward)
            assert not ess[2].any() and not ess[:, 2].any()

    def test_invalid_option_raises(self) -> None:
        """An unknown linkage name is rejected by the config and by the function."""
        with pytest.raises(ValueError, match="essential_forward_linkage"):
            ModelConfig(essential_forward_linkage="rasmussen")
        with pytest.raises(ValueError, match="forward"):
            estimate_essential_inputs_from_io_data(np.eye(2) * 0.1, x0=np.ones(2), forward="x")
