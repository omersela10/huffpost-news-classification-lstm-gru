"""Tests of the analysis of the test results (part_b/src/analysis.py), on made-up predictions."""

import pandas as pd
import pytest

pytest.importorskip("transformers", reason="Part B packages not installed")

from part_b.src import analysis  # noqa: E402
from part_b.src.data import Articles  # noqa: E402

CLASSES = ["A", "B", "C"]


@pytest.fixture
def table():
    #           row 0  1  2  3  4  5
    return pd.DataFrame({"row_id": [10, 11, 12, 13, 14, 15],
                         "label": [0, 0, 1, 1, 2, 2],
                         "m1": [0, 1, 1, 0, 2, 0],
                         "m2": [0, 1, 0, 0, 2, 1],
                         "m3": [1, 2, 1, 0, 2, 0]})


def test_per_class_is_the_mean_over_seeds(table):
    t = analysis.per_class(table, {"one": ["m1"], "two": ["m1", "m2"]}, CLASSES)
    # m1 for A: 1 right of 2 true and 3 predicted, F1 = 2 * 1 / (2 + 3)
    assert t.loc["A", "one"] == pytest.approx(0.4)
    # m2 for A: 1 right of 2 true and 3 predicted too, so the mean is the same
    assert t.loc["A", "two"] == pytest.approx(0.4)
    assert list(t.columns) == ["one", "two"] and list(t.index) == CLASSES


def test_confused_pairs_counts_both_directions(table):
    pairs = analysis.confused_pairs(table, ["m1", "m2"], CLASSES, n=2)
    top = pairs.iloc[0]
    assert (top["class 1"], top["class 2"]) == ("A", "B")
    # A -> B: m1 row 11, m2 row 11. B -> A: m1 row 13, m2 rows 12 and 13
    assert (top["1 answered as 2"], top["2 answered as 1"]) == (2, 3)
    assert top["share of answers"] == f"{100 * 5 / 12:.2f}%"


def test_all_wrong_and_the_error_sample(table, tiny_cfg):
    wrong = analysis.all_wrong(table, ["m1", "m2", "m3"])
    assert list(table.row_id[wrong]) == [11, 13, 15]  # every model wrong only on these
    articles = Articles(pd.DataFrame({"row_id": table.row_id, "split": "test",
                                      "label": "x", "y": table.label,
                                      "text": [f"text {r}" for r in table.row_id]}), CLASSES)
    sample = analysis.load_or_make_sample(tiny_cfg, table, ["m1", "m2", "m3"], articles,
                                          CLASSES, n=5, seed=0)
    assert list(sample.row_id) == [11, 13, 15]
    assert sample.loc[0, "text"] == "text 11" and sample.loc[0, "true class"] == "A"
    assert sample.loc[0, "most models answered"] == "B"
    assert sample.loc[0, "models that answered it"] == "2 of 3"
    assert analysis.agreement(sample) is None              # not sorted yet
    # a filled file is read, never written over
    sample[list(analysis.RATERS)] = [["label", "Label "], ["model", "little"],
                                     ["several", "several"]]
    sample.to_csv(analysis.sample_path(tiny_cfg), index=False)
    again = analysis.load_or_make_sample(tiny_cfg, table, ["m1"], articles, CLASSES, 5, 1)
    assert list(again.rater_1) == ["label", "model", "several"]
    res = analysis.agreement(again)
    assert res["agreement"] == pytest.approx(2 / 3) and res["articles"] == 3
    assert res["counts"].loc["label"].tolist() == [1, 1]
    assert -1 <= res["kappa"] <= 1


def test_agreement_kappa_and_unknown_kinds():
    full = pd.DataFrame({"rater_1": ["label", "model", "little", "several"] * 5,
                         "rater_2": ["label", "model", "little", "several"] * 5})
    assert analysis.agreement(full)["kappa"] == pytest.approx(1.0)
    bad = full.assign(rater_2=["typo"] * 20)
    with pytest.raises(ValueError, match="unknown kinds"):
        analysis.agreement(bad)
