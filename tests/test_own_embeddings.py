"""src/own_embeddings.py: Word2Vec on the train part, saved in the GloVe text format."""

import numpy as np
import pytest

from src import sweep
from src.embeddings import load_vectors
from src.experiments import run_or_load
from src.own_embeddings import (compare_vectors, embedding_configs, ensure_own_vectors, nearest,
                                own_path, save_text)
from tests.test_training import project  # noqa: F401  (the small dataset fixture)


def test_saved_vectors_load_like_glove(tmp_path):
    vectors = {"news": np.array([0.5, -1.0, 2.0], dtype=np.float32), "café": np.ones(3, np.float32)}
    path = tmp_path / "vectors.txt"
    save_text(vectors, path)
    from src.embeddings import load_glove
    loaded = load_glove(path)
    assert set(loaded) == {"news", "café"}
    assert np.allclose(loaded["news"], vectors["news"])


def test_nearest_by_cosine():
    vectors = {"a": np.array([1.0, 0.0]), "b": np.array([10.0, 1.0]), "c": np.array([0.0, 1.0])}
    assert nearest(vectors, "a", 2) == ["b", "c"]
    assert nearest(vectors, "missing") == []


def test_vectors_learn_from_train_articles_only(project):  # noqa: F811
    cfg = {**project, "embeddings_dir": str(project["cache_dir"]) + "_emb"}
    info = ensure_own_vectors(cfg, verbose=False)
    assert info["seconds"] is not None and own_path(cfg).exists()
    from src.dataset import prepare_data
    frame = prepare_data(cfg).frame
    train_words = {w for toks in frame.tokens[frame.split == "train"] for w in toks}
    vectors = load_vectors("own-w2v-300d", cfg["embeddings_dir"], train_words | {"never-seen"}, own_path(cfg))
    assert set(vectors) <= train_words and len(vectors) == info["words"]
    assert len(next(iter(vectors.values()))) == 300
    written = own_path(cfg).stat().st_mtime_ns
    again = ensure_own_vectors(cfg, verbose=False)            # saved: not trained again
    assert own_path(cfg).stat().st_mtime_ns == written
    assert again["words"] == info["words"] and again["seconds"] == info["seconds"]   # the saved facts


def test_a_network_trains_with_own_vectors(project):  # noqa: F811
    cfg = {**project, "embeddings_dir": str(project["cache_dir"]) + "_emb", "embedding": "own-w2v-300d",
           "max_epochs": 1, "run_name": "own_vectors_run"}
    ensure_own_vectors(cfg, verbose=False)
    row = run_or_load(cfg, verbose=False)["row"]
    assert row.embedding == "own-w2v-300d" and float(row.embedding_coverage) == pytest.approx(1.0)


def test_embedding_runs_start_from_the_best_run(project, monkeypatch):  # noqa: F811
    settings = {k: v for k, v in project.items() if k not in ("run_name", "cell_type")}
    monkeypatch.setattr(sweep, "BASE", {**settings, "max_epochs": 2})
    monkeypatch.setattr(sweep, "PLAN", [("hidden_size", [8])])
    monkeypatch.setattr(sweep, "SEEDS", [1])
    monkeypatch.setattr(sweep, "GRID", dict(num_layers=[2], hidden_size=[8], dropout=[0.3]))
    monkeypatch.setattr(sweep, "SCHEDULES", [dict(patience=3)])
    monkeypatch.setattr(sweep, "FINAL_SEEDS", [1])
    runs = embedding_configs("gru")
    steps = [step for step, _, _ in runs.values()]
    assert steps == ["own-w2v-300d", "own-w2v-300d", "random"]
    configs = [cfg for _, _, cfg in runs.values()]
    assert [c["seed"] for c in configs[:2]] == [project["seed"], 1]
    assert configs[2]["embedding"] == "random" and configs[2]["embedding_dim"] == 300
    assert len(set(runs)) == 3 and all(n.startswith("exp_gru_") for n in runs)


def test_vector_files_follow_the_settings(project):  # noqa: F811
    full = {**project, "quick": False}
    assert own_path({**full, "seed": 1}) == own_path({**full, "seed": 2})     # one file for all seeds
    assert own_path({**full, "min_freq": 3}) != own_path(full)                # other text, other file
    assert own_path({**full, "lowercase": False}) != own_path(full)
    quick = {**project, "quick": True}
    assert own_path({**quick, "seed": 1}) != own_path({**quick, "seed": 2})   # each seed has its own sample
    assert own_path(quick).name.startswith("own_word2vec_100d_")


def test_old_run_names_stay_the_same():
    # names of saved runs (results/runs_*.csv): the run naming must keep them
    gru, lstm = sweep.grid_configs("gru"), sweep.grid_configs("lstm")
    assert "exp_gru_l2_h512_d0.5" in gru and "exp_lstm_l3_h512_d0.5" in lstm
    best = gru["exp_gru_l2_h512_d0.5"][2]
    assert set(sweep.schedule_configs(best)) == {"exp_gru_l2_h512_d0.5_p4", "exp_gru_l2_h512_d0.5_plateau",
                                                 "exp_gru_l2_h512_d0.5_plateau_p4"}
    final = sweep.final_seed_configs(sweep.schedule_configs(best)["exp_gru_l2_h512_d0.5_plateau_p4"][2])
    assert set(final) == {"exp_gru_l2_h512_d0.5_plateau_p4_seed1", "exp_gru_l2_h512_d0.5_plateau_p4_seed2"}
    assert set(sweep.sweep_configs("lstm")) >= {"pilot_lstm_glove300", "exp_lstm_hidden_size_256", "exp_lstm_seed_1"}


def test_quick_embedding_runs_use_the_small_vectors(project, monkeypatch):  # noqa: F811
    settings = {k: v for k, v in project.items() if k not in ("run_name", "cell_type", "quick")}
    monkeypatch.setattr(sweep, "BASE", {**settings, "max_epochs": 2})
    monkeypatch.setattr(sweep, "QUICK", {"quick": True, "quick_fraction": 0.5})
    monkeypatch.setattr(sweep, "QUICK_PLAN", [("hidden_size", [8])])
    monkeypatch.setattr(sweep, "QUICK_SEEDS", [1])
    monkeypatch.setattr(sweep, "QUICK_GRID", dict(num_layers=[2], hidden_size=[8], dropout=[0.3]))
    monkeypatch.setattr(sweep, "QUICK_SCHEDULES", [dict(patience=3)])
    monkeypatch.setattr(sweep, "QUICK_FINAL_SEEDS", [1])
    monkeypatch.setattr(sweep, "best_run", lambda table: sweep.run_name("gru", quick=True))   # the base run wins
    runs = embedding_configs("gru", quick=True)
    configs = [cfg for _, _, cfg in runs.values()]
    assert [c["embedding"] for c in configs] == ["own-w2v-100d", "own-w2v-100d", "random"]
    assert configs[2]["embedding_dim"] == project["embedding_dim"]
    assert len(set(runs)) == 3


def test_compare_vectors_counts_coverage_and_saves(project, tmp_path):  # noqa: F811
    cfg = {**project, "embeddings_dir": str(tmp_path / "emb"), "results_dir": str(tmp_path / "res")}
    ensure_own_vectors(cfg, verbose=False)
    from src.dataset import prepare_data
    data = prepare_data(cfg)
    vocab = data.vocab.itos[2:]
    known = vocab[: len(vocab) // 2]                  # a fake pre-trained file with half the words
    save_text({w: np.ones(4, np.float32) * i for i, w in enumerate(known, 1)}, tmp_path / "emb" / "glove.6B.50d.txt")
    out = compare_vectors(cfg, "glove-6b-50d", words=[vocab[0], "never-seen"])
    cov = out["coverage"].set_index("vectors")
    assert cov.loc["own-w2v-300d", "share of words"] == 1
    assert cov.loc["glove-6b-50d", "with a vector"] == len(known)
    assert set(out["missing"].word) <= set(vocab) - set(known)
    assert out["neighbours"].set_index("word").loc["never-seen"].iloc[1:].tolist() == ["(no vector)"] * 2
    again = compare_vectors(cfg, "glove-6b-50d")             # loaded, not computed again
    assert again["coverage"].equals(out["coverage"])
