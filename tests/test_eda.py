"""Unit tests for src/eda.py on small hand-made data with known answers."""

import json
import struct
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src import eda


def make_df(rows):
    df = pd.DataFrame(rows, columns=["headline", "short_description", "category",
                                     "authors", "link", "date"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture
def small_df():
    return make_df([
        ("A b", "c d", "X", "Ann", "l1", "2014-01-01"),
        ("A b", "c d", "X", "Ann", "l2", "2014-01-02"),   # duplicate, same label
        ("E f", "", "Y", "", "l3", "2015-01-01"),
        ("E f", "", "Z", "", "l3", "2015-01-02"),         # duplicate, other label + dup link
        ("", "", "X", "", "l5", "2016-01-01"),            # no text
        ("", "", "Y", "", "l6", "2016-01-01"),            # no text, other label
        ("G", "h", "Y", "Bob", "l7", "2016-01-01"),
    ])


def test_load_dataset(tmp_path):
    path = tmp_path / "d.json"
    rows = [{"link": "l", "headline": "H", "category": "C", "short_description": "",
             "authors": "", "date": "2020-01-01"}] * 3
    path.write_text("\n".join(json.dumps(r) for r in rows))
    df = eda.load_dataset(path)
    assert list(df.row_id) == [0, 1, 2]
    assert len(df) == 3


def test_quality_report(small_df):
    q = eda.quality_report(small_df)["count"]
    assert q["rows"] == 7
    assert q["empty headline"] == 2
    assert q["empty short_description"] == 4
    assert q["both empty"] == 2
    assert q["empty authors"] == 4
    assert q["duplicate link (extra copies)"] == 1
    # pairs: (A b|c d) x2, (E f|) x2, (|) x2 -> 3 extra copies
    assert q["duplicate headline+description (extra copies)"] == 3
    # only "E f" is a real article with 2 labels. The empty rows do not count
    assert q["duplicate articles with DIFFERENT categories (groups)"] == 1


def test_noise_report():
    texts = pd.Series(["Trump\u2019s day", "see https://x.y/z", "plain", "#tag and @user"])
    n = eda.noise_report(texts)["texts"]
    assert n["curly quotes"] == 1
    assert n["URL"] == 1
    assert n["hashtag"] == 1
    assert n["@mention"] == 1
    assert n["HTML entity (&amp; ...)"] == 0


def test_add_tokens_and_length_stats(small_df):
    df = eda.add_tokens(small_df)
    # "A b . c d" -> 5 tokens, "E f" -> 2, "" -> 0, "G . h" -> 3
    assert df.len_text.tolist() == [5, 5, 2, 2, 0, 0, 3]
    assert df.len_headline.tolist() == [2, 2, 2, 2, 0, 0, 1]
    stats = eda.length_stats(df)
    # description mean only over non-empty descriptions: (2 + 2 + 1) / 3
    assert stats.loc["description", "mean"] == pytest.approx(5 / 3, abs=0.05)


def test_coverage_at_max_len():
    cov = eda.coverage_at_max_len(pd.Series([1, 2, 3, 10]), max_lens=(2,))
    assert cov.loc[2, "texts fully kept %"] == 50.0
    assert cov.loc[2, "tokens kept %"] == pytest.approx(100 * 7 / 16, abs=0.01)


def test_category_counts_and_by_year(small_df):
    counts = eda.category_counts(small_df)
    assert counts.loc["X", "count"] == 3 and counts.loc["Y", "count"] == 3
    assert counts["%"].sum() == pytest.approx(100, abs=0.05)
    by_year = eda.category_by_year(small_df)
    assert by_year.loc["X", 2014] == 2 and by_year.loc["Z", 2015] == 1
    assert by_year.values.sum() == len(small_df)


def test_is_word():
    words = ["trump", "COVID", "caf\u00e9", "covid-19", "u.s."]
    not_words = ["'s", "n't", "'re", ".", "19", "'", "``"]
    assert all(eda._is_word(w) for w in words)
    assert not any(eda._is_word(w) for w in not_words)


def test_word_counts_and_top_words():
    lists = [["the", "cat", "'s", "."], ["the", "cat", "dog"]]
    assert eda.word_counts(lists) == Counter({"the": 2, "cat": 2, "'s": 1, ".": 1, "dog": 1})
    top = eda.top_words(lists, n=5, remove_stopwords=True)
    assert top.word.tolist() == ["cat", "dog"]


def test_vocab_vs_min_freq():
    table = eda.vocab_vs_min_freq(Counter({"a": 3, "b": 1, "c": 2}), thresholds=(1, 2, 3))
    assert table["vocab size"].tolist() == [3, 2, 1]
    assert table.loc[2, "tokens covered %"] == pytest.approx(100 * 5 / 6, abs=0.01)


def test_oov_report():
    counter = Counter({"a": 6, "b": 3, "c": 1})
    r = eda.oov_report(counter, {"v": {"a"}}).loc["v"]
    assert r["OOV types %"] == pytest.approx(100 * 2 / 3, abs=0.01)
    assert r["OOV tokens %"] == pytest.approx(40.0)
    assert r["most frequent OOV"] == "b, c"
    r2 = eda.oov_report(counter, {"v": {"a"}}, min_freq=2).loc["v"]
    assert r2["vocab types"] == 2 and r2["OOV tokens %"] == pytest.approx(100 * 3 / 9, abs=0.01)


def test_glove_vocab(tmp_path):
    path = tmp_path / "g.txt"
    path.write_text("the 0.1 0.2\n's 0.3 0.4\ncovid 0.5 0.6\n", encoding="utf-8")
    assert eda.glove_vocab(path) == {"the", "'s", "covid"}


def test_word2vec_vocab(tmp_path):
    words, dim = ["New_York", "apple", "Apple"], 2
    path = tmp_path / "w.bin"
    with open(path, "wb") as f:
        f.write(f"{len(words)} {dim}\n".encode())
        for w in words:
            f.write(w.encode() + b" " + struct.pack(f"{dim}f", 0.5, -1.0) + b"\n")
    assert eda.word2vec_vocab(path) == set(words)


def test_category_tfidf():
    df = pd.DataFrame({
        "category": ["S", "S", "F", "F"],
        "tokens": [["goal", "match", "team"], ["goal", "team"],
                   ["recipe", "cake", "team"], ["recipe", "cake"]],
    })
    top, sim = eda.category_tfidf(df, n=2, min_df=1)
    assert "goal" in top.loc["S", "top TF-IDF terms"]
    assert "recipe" in top.loc["F", "top TF-IDF terms"]
    assert np.allclose(np.diag(sim.values), 1.0)
    assert np.allclose(sim.values, sim.values.T)
    assert 0 < sim.loc["S", "F"] < 1  # share only "team"


def test_compare_tokenizers():
    table = eda.compare_tokenizers(["a b.", "c"], {"split": str.split}, {"a", "c"},
                                   example="x y")
    row = table.loc["split"]
    assert row["OOV tokens %"] == pytest.approx(100 / 3, abs=0.01)  # "b." missing
    assert row["distinct tokens"] == 3
    assert row["example"] == "x | y"


def test_add_tokens_second_time_uses_the_cache(small_df, monkeypatch):
    eda._TOKEN_CACHE.clear()
    first = eda.add_tokens(small_df)
    monkeypatch.setattr(eda, "preprocess", lambda *a, **k: pytest.fail("tokenized again"))
    second = eda.add_tokens(small_df)
    cols = ["tokens", "len_headline", "len_description", "len_text"]
    assert first[cols].equals(second[cols])
    eda._TOKEN_CACHE.clear()


def test_add_tokens_cache_keeps_case_apart(small_df):
    eda._TOKEN_CACHE.clear()
    lower = eda.add_tokens(small_df, lowercase=True)
    cased = eda.add_tokens(small_df, lowercase=False)
    assert all(t == t.lower() for toks in lower.tokens for t in toks)
    assert any(t != t.lower() for toks in cased.tokens for t in toks)
    eda._TOKEN_CACHE.clear()
