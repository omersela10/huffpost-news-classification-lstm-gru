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


def test_all_wrong_and_the_error_examples(table):
    wrong = analysis.all_wrong(table, ["m1", "m2", "m3"])
    assert list(table.row_id[wrong]) == [11, 13, 15]  # every model wrong only on these
    articles = Articles(pd.DataFrame({"row_id": table.row_id, "split": "test",
                                      "category": [f"CAT {r}" for r in table.row_id],
                                      "label": "x", "y": table.label,
                                      "text": [f"text {r}" for r in table.row_id]}), CLASSES)
    examples = analysis.error_examples(table, ["m1", "m2", "m3"], articles, CLASSES, n=5, seed=0)
    assert list(examples.row_id) == [11, 13, 15]          # fewer than n: all of them, in order
    first = examples.iloc[0]
    assert (first["text"], first["original category"], first["true class"]) == \
        ("text 11", "CAT 11", "A")
    assert first["most models answered"] == "B"           # m1 and m2 said B, m3 said C
    assert first["models that answered it"] == "2 of 3"
    two = analysis.error_examples(table, ["m1", "m2", "m3"], articles, CLASSES, n=2, seed=0)
    again = analysis.error_examples(table, ["m1", "m2", "m3"], articles, CLASSES, n=2, seed=0)
    assert len(two) == 2 and two.equals(again)            # the same seed, the same examples
