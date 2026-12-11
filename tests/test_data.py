"""Unit tests for src/data.py."""

import pandas as pd
import pytest

from src.data import apply_mapping, clean_dataset, load_mapping


def test_clean_dataset_drops_empty_and_duplicates_keeps_first():
    df = pd.DataFrame({
        "row_id": [0, 1, 2, 3, 4],
        "headline": ["A", " A ", "", "B", ""],
        "short_description": ["x", "x", "", "", "only desc"],
        "category": ["NEW", "OLD", "X", "Y", "Z"],
    })
    out = clean_dataset(df)
    # row 1 = duplicate of row 0 after strip; row 2 has no text
    assert out.row_id.tolist() == [0, 3, 4]
    assert out.category.tolist()[0] == "NEW"  # first (newest) copy kept
    assert out.index.tolist() == [0, 1, 2]


def test_apply_mapping():
    df = pd.DataFrame({"category": ["a", "b", "a"]})
    out = apply_mapping(df, {"a": "A", "b": "B"})
    assert out.label.tolist() == ["A", "B", "A"]
    assert "label" not in df  # input not modified


def test_apply_mapping_fails_on_unmapped_category():
    with pytest.raises(KeyError, match="c"):
        apply_mapping(pd.DataFrame({"category": ["a", "c"]}), {"a": "A"})


def test_load_mapping(tmp_path):
    path = tmp_path / "m.json"
    path.write_text('{"mapping": {"a": "A"}, "classes": {}}', encoding="utf-8")
    assert load_mapping(path) == {"a": "A"}
