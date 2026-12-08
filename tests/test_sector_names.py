"""Optional descriptive sector names in the data table."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import _make_data_dict, _make_two_region_data_dict
from test_investment_closures import _model


def _with(d: dict, **extra) -> dict:
    out = dict(d)
    out.update(extra)
    return out


class TestSectorNames:
    def test_default_names_are_the_labels(self) -> None:
        m = _model(_make_data_dict(), 4)
        assert m.sector_names == list(m.sector_labels)

    @pytest.mark.parametrize("as_mapping", [False, True])
    def test_name_selects_the_same_sector_as_its_label(self, as_mapping: bool) -> None:
        d = _make_data_dict()
        labels = list(d["sector_labels"])
        names = [f"Industry {i}" for i in range(len(labels))]
        given = dict(zip(labels, names)) if as_mapping else names

        def run(key: str) -> np.ndarray:
            m = _model(_with(d, sector_names=given), 12)
            m.apply_output_constraint_shock(key, 3, 0.3)
            return m.run_model()["gdp"]

        assert _model(_with(d, sector_names=given), 4).sector_names == names
        np.testing.assert_array_equal(run(names[1]), run(labels[1]))

    def test_partial_mapping_keeps_labels_elsewhere(self) -> None:
        d = _make_data_dict()
        labels = list(d["sector_labels"])
        m = _model(_with(d, sector_names={labels[0]: "Farming"}), 4)
        assert m.sector_names == ["Farming"] + labels[1:]
        assert m.label_to_index["Farming"] == 0

    def test_names_do_not_change_results(self) -> None:
        d = _make_two_region_data_dict()
        names = [f"cell {i}" for i in range(len(d["sector_labels"]))]
        a = _model(d, 12).run_model()["gdp"]
        b = _model(_with(d, sector_names=names), 12).run_model()["gdp"]
        np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("bad, match", [
        (["a", "b"], "one entry per sector"),
        (["a", "a", "b"], "distinct"),
        (["a", "", "b"], "non-empty"),
        ({"nope": "x"}, "not sector labels"),
    ])
    def test_invalid_names_rejected(self, bad, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _model(_with(_make_data_dict(), sector_names=bad), 4)

    def test_name_equal_to_another_sectors_label_rejected(self) -> None:
        d = _make_data_dict()
        labels = list(d["sector_labels"])
        with pytest.raises(ValueError, match="label of a different sector"):
            _model(_with(d, sector_names=[labels[1], "x", "y"]), 4)

    def test_sector_labels_length_and_repeats(self) -> None:
        d = _make_data_dict()
        labels = list(d["sector_labels"])
        with pytest.raises(ValueError, match="one entry per row"):
            _model(_with(d, sector_labels=labels[:-1]), 4)
        # A repeated label loads, but cannot select a sector.
        m = _model(_with(d, sector_labels=[labels[0], labels[0], labels[2]]), 4)
        with pytest.raises(ValueError, match="several sectors"):
            m.apply_output_constraint_shock(labels[0], 2, 0.3)
        m.apply_output_constraint_shock(labels[2], 2, 0.3)

    def test_names_feed_the_les_and_klems_name_tables(self) -> None:
        from pyMacroIO.config import build_subsistence_shares_vector
        from conftest import _make_skill_data_dict
        d = _make_skill_data_dict()
        pool = ["Production of electricity", "Manufacture of glass", "Air transport"]
        n = len(d["sector_labels"])
        names = [pool[i] if i < len(pool) else f"Other {i}" for i in range(n)]
        plain = _model(d, 4, prod_function="klems")
        named = _model(_with(d, sector_names=names), 4, prod_function="klems")
        assert not plain.klems_masks["energy"].any()
        np.testing.assert_array_equal(named.klems_masks["energy"], [i == 0 for i in range(n)])
        assert len(set(build_subsistence_shares_vector(plain))) == 1
        assert len(set(build_subsistence_shares_vector(named))) > 1
