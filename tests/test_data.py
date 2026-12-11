"""Unit tests for src/data.py."""

import numpy as np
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
    # row 1 = duplicate of row 0 after strip, row 2 has no text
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


# --- split -----------------------------------------------------------------

from src.data import attach_split, load_split, save_split, split_dataset  # noqa: E402


@pytest.fixture
def split_df():
    """1,000 rows, 4 categories (40/30/20/10%), some repeated headlines."""
    rng = np.random.default_rng(0)
    cats = np.repeat(["A", "B", "C", "D"], [400, 300, 200, 100])
    heads = [f"story {i}" for i in range(1000)]
    for i in range(0, 60, 3):            # 20 headlines used 3 times each
        heads[i + 1] = heads[i + 2] = heads[i]
    heads[999] = "   "                     # empty headline -> its own group
    return pd.DataFrame({"row_id": rng.permutation(1000) + 10, "headline": heads,
                         "category": cats})


def test_split_covers_every_row_once(split_df):
    s = split_dataset(split_df)
    assert sorted(s.row_id) == sorted(split_df.row_id)
    assert s.row_id.is_monotonic_increasing
    assert set(s.split) == {"train", "val", "test"}


def test_split_sizes_and_stratification(split_df):
    s = attach_split(split_df, split_dataset(split_df, val_size=0.1, test_size=0.2))
    share = s.split.value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.7, abs=0.02)
    assert share["val"] == pytest.approx(0.1, abs=0.02)
    assert share["test"] == pytest.approx(0.2, abs=0.02)
    by_part = pd.crosstab(s.split, s.category, normalize="index")
    for part in ("train", "val", "test"):          # each part keeps the 40/30/20/10 mix
        assert by_part.loc[part].values == pytest.approx([0.4, 0.3, 0.2, 0.1], abs=0.03)


def test_same_headline_stays_in_one_part(split_df):
    s = attach_split(split_df, split_dataset(split_df))
    key = s.headline.str.strip().str.lower()
    assert s.groupby(key).split.nunique().max() == 1


def test_headline_grouping_ignores_case_and_spaces():
    df = pd.DataFrame({"row_id": range(40), "category": ["A", "B"] * 20,
                       "headline": [f"h{i}" for i in range(38)] + ["Sunday Roundup", " sunday roundup "]})
    s = attach_split(df, split_dataset(df, 0.25, 0.25))
    assert s.split.iloc[-1] == s.split.iloc[-2]


def test_split_is_deterministic_and_seed_dependent(split_df):
    a = split_dataset(split_df, seed=1)
    assert a.equals(split_dataset(split_df, seed=1))
    assert not a.equals(split_dataset(split_df, seed=2))


def test_split_without_grouping(split_df):
    s = split_dataset(split_df, group_col=None)
    assert len(s) == len(split_df)


@pytest.mark.parametrize("val, test", [(0, 0.1), (0.1, 0), (0.5, 0.5), (-0.1, 0.1)])
def test_split_rejects_bad_sizes(split_df, val, test):
    with pytest.raises(ValueError):
        split_dataset(split_df, val, test)


def test_split_too_few_rows_to_stratify():
    df = pd.DataFrame({"row_id": range(5), "headline": list("abcde"), "category": list("AAAAB")})
    with pytest.raises(ValueError, match="stratify"):
        split_dataset(df)


def test_save_load_roundtrip(tmp_path, split_df):
    s = split_dataset(split_df)
    path = tmp_path / "sub" / "split.csv"
    save_split(s, path)
    back = load_split(path)
    assert back.row_id.tolist() == s.row_id.tolist()
    assert back.split.tolist() == s.split.tolist()


@pytest.mark.parametrize("content, error", [
    ("row_id,part\n1,train\n", "columns"),
    ("row_id,split\n1,train\n1,val\n", "duplicate"),
    ("row_id,split\n1,train\n2,dev\n", "unknown"),
])
def test_load_split_validates(tmp_path, content, error):
    path = tmp_path / "s.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_split(path)


def test_attach_split_fails_on_missing_rows():
    df = pd.DataFrame({"row_id": [1, 2, 3]})
    with pytest.raises(ValueError, match="1 rows"):
        attach_split(df, pd.DataFrame({"row_id": [1, 2], "split": ["train", "val"]}))


def test_group_takes_its_most_frequent_category_ties_alphabetical():
    # 30 singleton rows per category + one group "x" with 2 B and 1 A, one tie group "t" (A, B).
    rows = [(f"a{i}", "A") for i in range(30)] + [(f"b{i}", "B") for i in range(30)]
    rows += [("x", "B"), ("x", "B"), ("x", "A"), ("t", "B"), ("t", "A")]
    df = pd.DataFrame(rows, columns=["headline", "category"]).assign(row_id=range(len(rows)))
    s = attach_split(df, split_dataset(df, 0.2, 0.2))
    assert s.groupby("headline").split.nunique().max() == 1
    assert s.split.notna().all()


@pytest.mark.parametrize("col", ["headline", "category"])
def test_split_rejects_missing_values(split_df, col):
    split_df.loc[3, col] = None
    with pytest.raises(ValueError, match="missing"):
        split_dataset(split_df)


def test_split_rejects_duplicate_row_ids(split_df):
    split_df.loc[1, "row_id"] = split_df.loc[0, "row_id"]
    with pytest.raises(ValueError, match="unique"):
        split_dataset(split_df)


def test_attach_split_fails_on_extra_rows():
    df = pd.DataFrame({"row_id": [1, 2]})
    with pytest.raises(ValueError, match="1 row ids"):
        attach_split(df, pd.DataFrame({"row_id": [1, 2, 3], "split": ["train", "val", "test"]}))


def test_save_split_uses_lf_line_endings(tmp_path, split_df):
    path = tmp_path / "s.csv"
    save_split(split_dataset(split_df), path)
    assert b"\r\n" not in path.read_bytes()


def test_make_split_check_mode(tmp_path, monkeypatch):
    """--check passes on the file it just wrote and fails on a changed file."""
    import importlib.util
    import json
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_split.py"
    spec = importlib.util.spec_from_file_location("make_split", script)
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    data_path = tmp_path / "d.json"
    rows = [{"headline": f"h{i}", "short_description": "d", "authors": "", "link": f"l{i}",
             "category": "AB"[i % 2], "date": "2020-01-01"} for i in range(100)]
    data_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "split.csv"

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["make_split.py", "--data_path", str(data_path),
                                          "--out", str(out), *args])
        ms.main()

    run()
    with pytest.raises(SystemExit) as e:
        run("--check")
    assert e.value.code == 0
    out.write_text(out.read_text().replace("train", "test", 1))
    with pytest.raises(SystemExit) as e:
        run("--check")
    assert e.value.code == 1
