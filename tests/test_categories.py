"""Unit tests for src/categories.py and the category mapping config."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import categories as cat

ROOT = Path(__file__).resolve().parents[1]


def sim_frame(values, names):
    return pd.DataFrame(np.array(values, dtype=float), index=names, columns=names)


def test_step_a_mapping():
    m = cat.step_a_mapping(["THE WORLDPOST", "TASTE", "POLITICS", "PARENTS"])
    assert m == {"THE WORLDPOST": "WORLDPOST", "TASTE": "FOOD & DRINK",
                 "POLITICS": "POLITICS", "PARENTS": "PARENTING"}


def test_step_a_groups_do_not_overlap():
    members = [c for group in cat.STEP_A_GROUPS.values() for c in group]
    assert len(members) == len(set(members))


def test_glove_centroid_similarity_identical_groups_score_one():
    vectors = {"goal": np.array([1.0, 0.0]), "cake": np.array([0.0, 1.0]),
               "vote": np.array([0.7, 0.7])}
    df = pd.DataFrame({"g": ["S1", "S2", "F", "P"],
                       "tokens": [["goal"], ["goal", "the"], ["cake"], ["vote"]]})
    sim = cat.glove_centroid_similarity(df, vectors, "g")
    assert sim.loc["S1", "S2"] == pytest.approx(1.0)   # same content words
    assert sim.loc["S1", "F"] < sim.loc["S1", "S2"]


def test_glove_centroid_similarity_group_without_vectors_fails():
    df = pd.DataFrame({"g": ["A", "B"], "tokens": [["goal"], ["unknownword"]]})
    with pytest.raises(ValueError, match="B"):
        cat.glove_centroid_similarity(df, {"goal": np.array([1.0, 0.0])}, "g")


def test_glove_centroid_similarity():
    vectors = {"goal": np.array([1.0, 0.0, 0.0]), "match": np.array([0.9, 0.1, 0.0]),
               "cake": np.array([0.0, 1.0, 0.0]), "oven": np.array([0.0, 0.9, 0.1]),
               "vote": np.array([0.0, 0.0, 1.0])}
    df = pd.DataFrame({"g": ["S", "S", "F", "P"],
                       "tokens": [["the", "goal"], ["match"], ["cake", "oven"], ["vote", "."]]})
    sim = cat.glove_centroid_similarity(df, vectors, "g")
    assert np.allclose(np.diag(sim.values), 1.0)
    assert np.allclose(sim.values, sim.values.T)
    assert sim.index.tolist() == ["F", "P", "S"]


def test_unigrams_bigrams():
    assert cat.unigrams_bigrams(["a", "b", "c"]) == ["a", "b", "c", "a b", "b c"]
    assert cat.unigrams_bigrams([]) == []


def test_confusion_similarity_zero_row_fails():
    cm = pd.DataFrame([[0, 0], [1, 9]], index=["a", "b"], columns=["a", "b"])
    with pytest.raises(ValueError):
        cat.confusion_similarity(cm)


def test_confusion_similarity():
    cm = pd.DataFrame([[8, 2], [1, 9]], index=["a", "b"], columns=["a", "b"])
    sim = cat.confusion_similarity(cm)
    assert sim.loc["a", "b"] == pytest.approx((0.2 + 0.1) / 2)
    assert sim.loc["a", "b"] == sim.loc["b", "a"]
    assert sim.loc["a", "a"] == 1.0


def test_top_pairs():
    sim = sim_frame([[1, .9, .1], [.9, 1, .5], [.1, .5, 1]], ["a", "b", "c"])
    pairs = cat.top_pairs(sim, 2)
    assert list(pairs.index) == [("a", "b"), ("b", "c")]
    # asking for more than exist: every distinct pair exactly once, no NaN
    everything = cat.top_pairs(sim, 100)
    assert len(everything) == 3 and everything.notna().all()


def test_combined_similarity_uses_ranks():
    names = ["a", "b", "c"]
    v1 = sim_frame([[1, .9, .1], [.9, 1, .5], [.1, .5, 1]], names)   # a-b closest
    v2 = sim_frame([[1, .03, .01], [.03, 1, .02], [.01, .02, 1]], names)  # same order, tiny scale
    comb = cat.combined_similarity({"x": v1, "y": v2})
    assert comb.loc["a", "b"] == pytest.approx(1.0)       # top rank in both views
    assert comb.loc["a", "c"] < comb.loc["b", "c"] < comb.loc["a", "b"]
    assert np.allclose(comb.values, comb.values.T)


def test_cluster_two_obvious_groups():
    names = ["a", "b", "c", "d"]
    sim = sim_frame([[1, .9, .1, .1], [.9, 1, .1, .1], [.1, .1, 1, .8], [.1, .1, .8, 1]], names)
    c = cat.cluster(sim, 2)
    assert c["a"] == c["b"] and c["c"] == c["d"] and c["a"] != c["c"]


def test_pairs_by_agreement():
    names = ["a", "b", "c", "d"]
    close_ab = sim_frame([[1, .9, .1, .1], [.9, 1, .1, .1], [.1, .1, 1, .8], [.1, .1, .8, 1]], names)
    close_ac = sim_frame([[1, .1, .9, .1], [.1, 1, .1, .8], [.9, .1, 1, .1], [.1, .8, .1, 1]], names)
    table = cat.pairs_by_agreement({"v1": close_ab, "v2": close_ab, "v3": close_ac}, k=2)
    top = table.iloc[0]
    assert (top["category A"], top["views agreeing"]) == ("a", 2)


def test_cut_height_gives_k_clusters_and_leaf_order():
    from scipy.cluster.hierarchy import fcluster
    rng = np.random.default_rng(1)
    names = [f"c{i}" for i in range(12)]
    a = rng.random((12, 12))
    a = (a + a.T) / 4
    np.fill_diagonal(a, 1.0)
    sim = sim_frame(a, names)
    z = cat._linkage(sim)
    for k in (3, 6, 8):
        assert len(set(fcluster(z, cat.cut_height(z, k), "distance"))) == k
    assert sorted(cat.leaf_order(sim)) == sorted(names)  # a permutation of all names


def test_balance_table():
    t = cat.balance_table(pd.Series(["x", "x", "x", "y"]))
    assert t.loc["x", "articles"] == 3 and t.loc["y", "%"] == 25.0


def test_score_mapping_on_separable_data():
    sport = [["goal", "team", "match"], ["team", "win", "goal"], ["match", "win", "team"]]
    food = [["cake", "oven", "bake"], ["oven", "recipe", "cake"], ["bake", "recipe", "oven"]]
    tokens = (sport * 10) + (food * 10)
    cats = pd.Series(["a1"] * 15 + ["a2"] * 15 + ["b"] * 30)
    s = cat.score_mapping(tokens, cats, {"a1": "A", "a2": "A", "b": "B"}, folds=3, n_jobs=1)
    assert s["classes"] == 2
    assert s["baseline macro-F1"] == pytest.approx(1.0)
    assert s["largest / smallest"] == 1.0


def test_score_mapping_unmapped_category_fails():
    with pytest.raises(KeyError, match="c"):
        cat.score_mapping([["x"]] * 2, pd.Series(["a", "c"]), {"a": "A"})


# --- the committed mapping file -------------------------------------------

@pytest.fixture(scope="module")
def config():
    return json.loads((ROOT / "configs" / "category_mapping.json").read_text(encoding="utf-8"))


def test_mapping_covers_exactly_the_42_categories(config):
    table_rows = [line.split("|") for line in
                  (ROOT / "data" / "categories.md").read_text(encoding="utf-8").splitlines()
                  if line.startswith("| ") and line.split("|")[1].strip().isdigit()]
    categories = {row[2].strip() for row in table_rows}
    assert len(categories) == 42
    assert set(config["mapping"]) == categories


def test_mapping_has_6_to_8_classes_consistent_with_members(config):
    classes = config["classes"]
    assert 6 <= len(classes) <= 8
    assert set(config["mapping"].values()) == set(classes)
    for name, info in classes.items():
        assert info["reason"].strip()
        for member in info["members"]:
            assert config["mapping"][member] == name


def test_mapping_keeps_step_a_groups_together(config):
    for members in cat.STEP_A_GROUPS.values():
        assert len({config["mapping"][c] for c in members}) == 1, members
