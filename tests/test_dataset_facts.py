"""Facts about the real dataset that the EDA notebook and report state.

These read data/news_category_dataset.json (no tokenizing, ~5 s). If the data or
the EDA code changes, a failing test shows which reported number is no longer true.
"""

from pathlib import Path

import pandas as pd
import pytest

from src import eda

DATA = Path(__file__).resolve().parents[1] / "data" / "news_category_dataset.json"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="dataset not present")


@pytest.fixture(scope="module")
def df():
    return eda.load_dataset(DATA)


def test_size_and_categories(df):
    assert len(df) == 209_527
    assert df.category.nunique() == 42


def test_quality_numbers(df):
    q = eda.quality_report(df)["count"]
    assert q["empty headline"] == 6
    assert q["empty short_description"] == 19_712
    assert q["both empty"] == 5
    assert q["empty authors"] == 37_418
    assert q["duplicate link (extra copies)"] == 41
    assert q["duplicate headline+description (extra copies)"] == 489
    assert q["duplicate articles with DIFFERENT categories (groups)"] == 14


def test_imbalance(df):
    counts = eda.category_counts(df)
    assert counts.index[0] == "POLITICS" and counts["count"].iloc[0] == 35_602
    assert counts.index[-1] == "EDUCATION"
    assert counts["count"].iloc[0] / counts["count"].iloc[-1] == pytest.approx(35.1, abs=0.05)


def test_dates_sorted_newest_first(df):
    assert df.date.is_monotonic_decreasing
    assert str(df.date.min().date()) == "2012-01-28"
    assert str(df.date.max().date()) == "2022-09-23"


def test_renamed_sections_by_year(df):
    by_year = eda.category_by_year(df)
    assert by_year.loc["U.S. NEWS", 2017] == 0 and by_year.loc["U.S. NEWS", 2018] == 169
    assert by_year.loc["HEALTHY LIVING", 2013] == 0 and by_year.loc["WELLNESS", 2015] == 0
    assert by_year.loc["TASTE", 2013] == 0 and by_year.loc["FOOD & DRINK", 2015] == 0


def test_noise_numbers(df):
    n = eda.noise_report(df.headline + " " + df.short_description)["texts"]
    assert n["curly quotes"] == 19_945
    assert n["URL"] == 156
    assert n["HTML entity (&amp; ...)"] == 0 and n["HTML tag"] == 0


def test_merged_classes_balance(df):
    from src.data import apply_mapping, clean_dataset, load_mapping
    mapping = load_mapping(Path(__file__).resolve().parents[1] / "configs" / "category_mapping.json")
    clean = clean_dataset(df)
    assert len(clean) == 209_037  # 209,527 - 5 empty - 485 more duplicate copies
    share = apply_mapping(clean, mapping).label.value_counts(normalize=True) * 100
    assert len(share) == 8
    assert share.max() == pytest.approx(17.0, abs=0.05)   # POLITICS
    assert share.min() == pytest.approx(8.7, abs=0.05)    # IDENTITY & VOICES
    assert share.max() / share.min() < 2


def test_committed_split_file(df):
    from src.data import attach_split, clean_dataset, load_split, split_dataset
    root = Path(__file__).resolve().parents[1]
    saved = load_split(root / "data" / "splits" / "split.csv")
    clean = clean_dataset(df)
    fresh = split_dataset(clean)                       # defaults = the committed split
    assert saved.row_id.tolist() == fresh.row_id.tolist()
    assert saved.split.tolist() == fresh.split.tolist()  # reproducible from the script
    s = attach_split(clean, saved)
    share = s.split.value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.8, abs=0.005)
    assert share["val"] == pytest.approx(0.1, abs=0.005)
    assert share["test"] == pytest.approx(0.1, abs=0.005)
    key = s.headline.str.strip().str.lower()
    assert s.groupby(key).split.nunique().max() == 1    # no headline in two parts
    by_cat = pd.crosstab(s.category, s.split, normalize="index")
    assert (by_cat["train"] - 0.8).abs().max() < 0.03   # every category ~80% in train
