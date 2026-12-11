"""src/dataset.py, src/embeddings.py (matrix), src/train.py, src/evaluate.py on a small fake dataset."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import data as data_mod
from src.config import load_config
from src.dataset import collate, prepare_data, quick_sample, tokenize_rows
from src.embeddings import build_embedding_matrix
from src.evaluate import confusion_table, per_class_report, plot_confusion, plot_history
from src.train import (ADDED_COLUMNS, RUN_COLUMNS, append_run, check_runs_file,
                       class_weight_tensor, train, upgrade_runs_file)
from src.embeddings import load_word2vec, load_glove

WORDS = {"A": "senate vote election law", "B": "recipe cake dinner oven", "C": "movie actor film star"}


@pytest.fixture
def project(tmp_path):
    """A tiny dataset (3 categories -> 2 classes) with its split and mapping files."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(600):
        cat = "ABC"[i % 3]
        words = rng.choice(WORDS[cat].split(), size=3).tolist() + rng.choice(["the", "a", "news"], 2).tolist()
        rows.append({"link": f"l{i}", "headline": " ".join(words), "category": cat,
                     "short_description": f"story number {i}", "authors": "", "date": "2020-01-01"})
    data_path = tmp_path / "news.json"
    data_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"mapping": {"A": "POL", "B": "LIFE", "C": "LIFE"}}), encoding="utf-8")
    split = tmp_path / "split.csv"
    df = data_mod.clean_dataset(data_mod.load_raw(data_path))
    data_mod.save_split(data_mod.split_dataset(df, 0.2, 0.2), split)
    return load_config(overrides={
        "data_path": str(data_path), "split_path": str(split), "mapping_path": str(mapping),
        "cache_dir": str(tmp_path / "cache"), "results_dir": str(tmp_path / "results"),
        "checkpoint_dir": str(tmp_path / "ckpt"), "embedding": "random", "embedding_dim": 16,
        "hidden_size": 16, "batch_size": 32, "max_epochs": 4, "patience": 2, "device": "cpu",
        "lr": 0.01, "min_freq": 1, "run_name": "test_run"})


def test_collate_pads_and_keeps_lengths():
    ids, lengths, labels = collate([(torch.tensor([5, 6, 7]), torch.tensor(1)),
                                    (torch.tensor([8]), torch.tensor(0))])
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert lengths.tolist() == [3, 1] and labels.tolist() == [1, 0]


def test_prepare_data(project):
    d = prepare_data(project)
    assert d.classes == ["LIFE", "POL"]
    sizes = np.array([len(d.train), len(d.val), len(d.test)])
    assert sizes.sum() == 600                                    # same headline = same part,
    assert sizes / 600 == pytest.approx([0.6, 0.2, 0.2], abs=0.03)  # so sizes are close, not exact
    train_words = {t for toks in d.frame.tokens[d.frame.split == "train"] for t in toks}
    assert set(d.vocab.itos[2:]) <= train_words                 # vocabulary from train only
    assert max(len(x) for x in d.train.ids) <= project["max_len"]


def test_tokens_are_cached(project, monkeypatch):
    d = prepare_data(project)
    import src.dataset as ds
    monkeypatch.setattr(ds, "preprocess", lambda *a, **k: pytest.fail("cache not used"))
    again = tokenize_rows(d.frame, project)
    assert again.tolist() == d.frame.tokens.tolist()


def test_quick_sample_keeps_every_split_and_class():
    df = pd.DataFrame({"row_id": range(400), "split": ["train"] * 300 + ["val"] * 50 + ["test"] * 50,
                       "label": ["x", "y"] * 200})
    q = quick_sample(df, 0.1, seed=1)
    assert len(q) == 15 + 15 + 2 * 4                  # 10% per group: round(2.5) = 2
    assert set(map(tuple, q[["split", "label"]].drop_duplicates().values)) == \
        set(map(tuple, df[["split", "label"]].drop_duplicates().values))
    assert q.equals(quick_sample(df, 0.1, seed=1))


def test_embedding_matrix():
    itos = ["<pad>", "<unk>", "paris", "obama", "zzz"]
    vectors = {"paris": np.ones(4, np.float32), "Obama": np.full(4, 2, np.float32)}  # case variant
    matrix, coverage, pretrained = build_embedding_matrix(itos, vectors, 4, seed=0)
    assert pretrained.tolist() == [False, False, True, True, False]
    assert matrix.shape == (5, 4) and matrix.dtype == np.float32
    assert (matrix[0] == 0).all()                                # padding row
    assert (matrix[2] == 1).all() and (matrix[3] == 2).all()
    assert coverage == pytest.approx(2 / 3)                       # paris, obama of paris, obama, zzz
    with pytest.raises(ValueError):
        build_embedding_matrix(itos, {"paris": np.ones(3, np.float32)}, 4)


def test_class_weights():
    w = class_weight_tensor(torch.tensor([0, 0, 0, 1]), 2)
    assert w.tolist() == pytest.approx([4 / 6, 2.0])


def test_train_end_to_end(project, tmp_path):
    out = train(project, verbose=False)
    assert out["metrics"]["val"]["macro_f1"] > 0.9                 # the classes are easy
    assert "test" not in out["metrics"]                           # test only when asked
    runs = pd.read_csv(tmp_path / "results" / "runs_gru.csv")
    assert list(runs.columns) == RUN_COLUMNS and len(runs) == 1
    assert runs.run_name[0] == "test_run" and pd.isna(runs.test_macro_f1[0])
    assert runs.best_epoch[0] == out["history"].val_macro_f1.idxmax() + 1
    assert (tmp_path / "results" / "history" / "test_run.csv").exists()
    ckpt = torch.load(tmp_path / "ckpt" / "test_run.pt", map_location="cpu", weights_only=True)
    assert ckpt["classes"] == ["LIFE", "POL"] and ckpt["config"]["cell_type"] == "gru"


def test_train_is_reproducible_and_logs_both_networks(project, tmp_path):
    a = train({**project, "cell_type": "lstm", "evaluate_test": True, "run_name": "a"}, verbose=False)
    b = train({**project, "cell_type": "lstm", "evaluate_test": True, "run_name": "b"}, verbose=False)
    timing = ["seconds", "train_seconds", "val_seconds"]
    assert a["history"].drop(columns=timing).equals(b["history"].drop(columns=timing))
    runs = pd.read_csv(tmp_path / "results" / "runs_lstm.csv")
    assert len(runs) == 2 and runs.test_macro_f1.notna().all()
    assert not (tmp_path / "results" / "runs_gru.csv").exists()


def test_early_stopping(project):
    out = train({**project, "lr": 1e-9, "max_epochs": 10, "patience": 2, "run_name": "es"}, verbose=False)
    assert len(out["history"]) == 3                               # best at 1, then 2 without gain


def test_quick_mode(project):
    full = len(prepare_data(project).train)
    out = train({**project, "quick": True, "quick_fraction": 0.5, "quick_epochs": 1, "run_name": "q"},
                verbose=False)
    assert len(out["history"]) == 1
    assert len(out["data"].train) == pytest.approx(full / 2, abs=2)


def test_append_run_refuses_other_columns(tmp_path):
    path = tmp_path / "runs.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        append_run({"run_name": "x"}, path)


def test_reports_and_plots():
    y, p = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    table = confusion_table(y, p, ["a", "b"])
    assert table.loc["a"].tolist() == [50, 50] and table.loc["b"].tolist() == [0, 100]
    assert per_class_report(y, p, ["a", "b"]).loc["b", "recall"] == 1
    plot_confusion(table, "t")
    plot_history(pd.DataFrame({"epoch": [1, 2], "train_loss": [1, .5], "val_loss": [1, .6],
                               "train_macro_f1": [.5, .8], "val_macro_f1": [.4, .7]}))


def test_options_run_end_to_end(project, tmp_path):
    out = train({**project, "class_weights": True, "lr_scheduler": "plateau", "optimizer": "adamw",
                 "pooling": "mean", "num_layers": 2, "run_name": "opts"}, verbose=False)
    assert out["metrics"]["val"]["macro_f1"] > 0.9
    row = pd.read_csv(tmp_path / "results" / "runs_gru.csv").iloc[0]
    assert row.class_weights and row.lr_scheduler == "plateau" and row.num_layers == 2
    assert row.embedding_dim == 16 and not row.freeze_embeddings   # random vectors are trained


def test_run_name_must_be_new(project):
    train({**project, "max_epochs": 1}, verbose=False)
    with pytest.raises(ValueError, match="already exists"):
        train({**project, "max_epochs": 1}, verbose=False)


def test_bad_runs_file_fails_before_training(project, tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "runs_gru.csv").write_text("a,b\n", encoding="utf-8")
    import src.train as tr
    monkeypatch.setattr(tr, "prepare_data", lambda cfg: pytest.fail("trained anyway"))
    with pytest.raises(ValueError, match="columns"):
        train(project, verbose=False)


def test_data_with_other_settings_is_refused(project):
    d = prepare_data(project)
    with pytest.raises(ValueError, match="max_len"):
        train({**project, "max_len": 8}, data=d, verbose=False)
    train({**project, "seed": 7, "run_name": "s7"}, data=d, verbose=False)   # seed only matters in quick mode


def test_broken_cache_is_rebuilt(project):
    from src.dataset import _cache_path
    d = prepare_data(project)
    _cache_path(project).write_bytes(b"not a pickle")
    assert tokenize_rows(d.frame, project).tolist() == d.frame.tokens.tolist()


def test_parallel_cache_writers(project, tmp_path):
    """Several processes filling an empty cache at once must all succeed."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from src.dataset import prepare_data; "
            "prepare_data(json.loads(sys.argv[2]))")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(root), json.dumps(project)],
                              stderr=subprocess.PIPE) for _ in range(4)]
    errors = [p.communicate()[1].decode() for p in procs if p.wait() != 0]
    assert not errors, errors[0]
    assert not list((tmp_path / "cache").glob("*.part"))


def test_word2vec_reader(tmp_path):
    """Binary format: header, then word + space + float32 values (newline between vectors)."""
    vecs = {"king": [1, 2, 3], "Queen": [4, 5, 6], "a_b": [7, 8, 9]}
    raw = b"3 3\n" + b"".join(w.encode() + b" " + np.array(v, "<f4").tobytes() + b"\n" for w, v in vecs.items())
    path = tmp_path / "w2v.bin"
    path.write_bytes(raw)
    out = load_word2vec(path, {"Queen", "a_b", "missing"})
    assert sorted(out) == ["Queen", "a_b"] and out["Queen"].tolist() == [4, 5, 6]
    assert sorted(load_word2vec(path)) == ["Queen", "a_b", "king"]
    path.write_bytes(raw[:-6])
    with pytest.raises(ValueError):
        load_word2vec(path)


def test_glove_reader(tmp_path):
    path = tmp_path / "g.txt"
    path.write_text("the 0.1 0.2\ncat 1 2\n", encoding="utf-8")
    assert load_glove(path, {"cat"})["cat"].tolist() == [1, 2]


def test_train_oov_row_flag_is_logged(project, tmp_path, monkeypatch):
    """With pre-trained vectors, frozen + train_oov is logged as such."""
    import src.train as tr
    itos_vectors = {"senate": np.ones(16, np.float32), "recipe": np.full(16, 2, np.float32)}
    monkeypatch.setattr(tr, "load_vectors", lambda name, folder, words: itos_vectors)
    out = train({**project, "embedding": "glove-6b-100d", "run_name": "oov"}, verbose=False)
    row = pd.read_csv(tmp_path / "results" / "runs_gru.csv").iloc[0]
    assert row.freeze_embeddings and row.train_oov
    w = out["model"].embedding.weight.detach().cpu()
    vocab = out["data"].vocab
    assert (w[vocab.stoi["senate"]] == 1).all() and (w[vocab.stoi["recipe"]] == 2).all()


def test_run_or_load(project, tmp_path, monkeypatch):
    from src import experiments
    cfg = {**project, "run_name": "exp1", "max_epochs": 2}
    first = experiments.run_or_load(cfg, verbose=False)
    assert (tmp_path / "results" / "runs_detail" / "exp1_confusion.csv").exists()
    assert first["confusion"].shape == (2, 2)
    real_train = experiments.train
    monkeypatch.setattr(experiments, "train", lambda *a, **k: pytest.fail("trained again"))
    again = experiments.run_or_load(cfg, verbose=False)
    assert again["row"].val_macro_f1 == first["row"].val_macro_f1
    assert again["history"].val_macro_f1.tolist() == pytest.approx(first["history"].val_macro_f1.tolist())
    assert again["confusion"].values.flatten().tolist() == pytest.approx(first["confusion"].values.flatten().tolist())
    with pytest.raises(ValueError, match="hidden_size"):              # settings changed, same name
        experiments.run_or_load({**cfg, "hidden_size": 32}, verbose=False)
    monkeypatch.setattr(experiments, "train", real_train)
    experiments.run_or_load(cfg, retrain=True, verbose=False)          # replaces, no duplicate row
    runs = experiments.load_runs(tmp_path / "results")
    assert runs.run_name.tolist() == ["exp1"]


def test_run_or_load_needs_a_name(project):
    from src import experiments
    with pytest.raises(ValueError, match="run_name"):
        experiments.run_or_load({**project, "run_name": None})


def test_half_saved_run_is_trained_again(project, tmp_path):
    from src import experiments
    cfg = {**project, "run_name": "half", "max_epochs": 1}
    experiments.run_or_load(cfg, verbose=False)
    (tmp_path / "results" / "runs_detail" / "half_confusion.csv").unlink()   # interrupted
    assert not experiments.is_saved(cfg)
    out = experiments.run_or_load(cfg, verbose=False)
    assert "model" in out                                                    # trained, not loaded
    assert experiments.load_runs(tmp_path / "results").run_name.tolist() == ["half"]


def test_forget_leaves_runs_with_a_longer_name(project, tmp_path):
    from src import experiments
    a, b = {**project, "run_name": "x", "max_epochs": 1}, {**project, "run_name": "x_y", "max_epochs": 1}
    experiments.run_or_load(a, verbose=False)
    experiments.run_or_load(b, verbose=False)
    experiments.forget(a)
    assert experiments.is_saved(b) and not experiments.is_saved(a)


def test_adamw_weight_decay_keeps_pretrained_rows(project, monkeypatch):
    """Through train(): AdamW with weight decay must not shrink the frozen pre-trained rows."""
    import src.train as tr
    vectors = {"senate": np.ones(16, np.float32), "recipe": np.full(16, 2, np.float32)}
    monkeypatch.setattr(tr, "load_vectors", lambda name, folder, words: vectors)
    out = train({**project, "embedding": "glove-6b-100d", "optimizer": "adamw", "weight_decay": 0.5,
                 "lr": 0.05, "run_name": "wd"}, verbose=False)
    w, vocab = out["model"].embedding.weight.detach().cpu(), out["data"].vocab
    assert (w[vocab.stoi["senate"]] == 1).all() and (w[vocab.stoi["recipe"]] == 2).all()
    assert (w[0] == 0).all()


def test_runtime_is_logged(project, tmp_path):
    out = train({**project, "run_name": "timed"}, verbose=False)
    h = out["history"]
    assert {"train_seconds", "val_seconds"} <= set(h.columns)
    assert (h.train_seconds > 0).all() and (h.val_seconds > 0).all()
    assert (h.train_seconds + h.val_seconds <= h.seconds + 1e-6).all()
    runs = pd.read_csv(tmp_path / "results" / "runs_gru.csv")
    assert runs.val_seconds_per_epoch[0] >= 0                       # rounded, tiny data
    assert pd.isna(runs.gpu_memory_mb[0])                          # CPU run: no GPU memory


def test_old_runs_file_is_upgraded_and_keeps_its_values(project, tmp_path):
    old = tmp_path / "results" / "runs_gru.csv"
    old.parent.mkdir(parents=True)
    old_columns = RUN_COLUMNS[:-len(ADDED_COLUMNS)]
    values = [str(i) + ".50" for i in range(len(old_columns))]
    old.write_text(",".join(old_columns) + "\n" + ",".join(values) + "\n")
    assert upgrade_runs_file(old)
    rows = old.read_text().splitlines()
    assert rows[0].split(",") == RUN_COLUMNS
    assert rows[1] == ",".join(values) + "," * len(ADDED_COLUMNS)     # same text, empty new cells
    assert not upgrade_runs_file(old)                               # once is enough
    check_runs_file(old)
    train({**project, "run_name": "after_upgrade"}, verbose=False)    # new rows append fine
    runs = pd.read_csv(old)
    assert len(runs) == 2 and runs.run_name.tolist() == ["0.50", "after_upgrade"]


def test_other_runs_files_are_not_upgraded(tmp_path):
    f = tmp_path / "runs_gru.csv"
    f.write_text("run_name,something_else\nx,1\n")
    assert not upgrade_runs_file(f)
    with pytest.raises(ValueError):
        check_runs_file(f)
    assert f.read_text() == "run_name,something_else\nx,1\n"


def test_runtime_columns_are_not_settings(project, tmp_path):
    from src.experiments import changed_settings, run_or_load
    cfg = {**project, "run_name": "load_me"}
    run_or_load(cfg, verbose=False)
    row = pd.read_csv(tmp_path / "results" / "runs_gru.csv").iloc[-1].copy()
    row["val_seconds_per_epoch"], row["gpu_memory_mb"] = 99.0, 1234
    assert changed_settings(cfg, row) == []


def test_upgrade_drops_blank_lines_and_leaves_no_temp_file(tmp_path):
    f = tmp_path / "runs_gru.csv"
    old_columns = RUN_COLUMNS[:-len(ADDED_COLUMNS)]
    f.write_text(",".join(old_columns) + "\r\n" + ",".join(["x"] * len(old_columns)) + "\r\n\r\n")
    assert upgrade_runs_file(f)
    runs = pd.read_csv(f)
    assert list(runs.columns) == RUN_COLUMNS and len(runs) == 1 and runs.run_name[0] == "x"
    assert [p.name for p in tmp_path.iterdir()] == ["runs_gru.csv"]


def test_forget_keeps_the_other_rows_as_written(project, tmp_path):
    from src.experiments import forget, run_or_load
    for name in ("keep", "drop"):
        run_or_load({**project, "run_name": name}, verbose=False)
    runs_file = tmp_path / "results" / "runs_gru.csv"
    before = runs_file.read_text().splitlines()
    forget({**project, "run_name": "drop"})
    after = runs_file.read_text().splitlines()
    assert after == [line for line in before if not line.startswith("drop,")]
    assert len(after) == 2
