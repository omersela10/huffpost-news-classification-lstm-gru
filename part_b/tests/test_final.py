"""Tests of the test-part scoring (part_b/src/final.py) and the speed measurements
(part_b/src/benchmark.py), on the tiny model and made-up predictions."""

import numpy as np
import pandas as pd
import pytest
import torch

transformers = pytest.importorskip("transformers", reason="Part B packages not installed")

from part_b.src import benchmark, final  # noqa: E402

QUIET = {"log": lambda m: None}
CPU = torch.device("cpu")


def write_test(cfg, name, labels, preds, k=3, seed=0):
    """A made-up test predictions file (logits that agree with the predictions)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(len(labels), k))
    logits[np.arange(len(labels)), preds] += 10
    frame = pd.DataFrame({"row_id": np.arange(len(labels)), "label": labels, "pred": preds})
    for j in range(k):
        frame[f"logit_{j}"] = logits[:, j]
    path = final.test_path(cfg, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def test_scoring_a_saved_run_on_the_test_part(tiny_cfg, more_articles, monkeypatch):
    from part_b.src.runs import run_name, train_and_save, weights_path

    monkeypatch.setattr("part_b.src.data.load_articles", lambda cfg: more_articles)
    run = {**tiny_cfg, "lr": 5e-3, "max_epochs": 2}
    train_and_save(run, CPU, **QUIET)
    items = {m: {"name": f"{run_name(run)}_{m}", "group": m, "cfg": run, "method": m,
                 "level": 0.0} for m in ("fp32", "int8")}
    out = {m: final.load_or_test(it, device=CPU, **QUIET) for m, it in items.items()}
    test = more_articles.part("test")
    for frame in out.values():
        assert sorted(frame.row_id) == sorted(test.row_id)          # every test article
        assert list(frame.row_id) == sorted(frame.row_id)
    assert (out["fp32"].label.to_numpy() == test.sort_values("row_id").y.to_numpy()).all()
    changed = final.test_compare(run, items["fp32"]["name"], items["int8"]["name"])
    assert 0 <= changed["flips"] <= 1 and changed["kl"] >= 0
    # scored models are read, not scored again: here the weights are gone
    import shutil
    shutil.rmtree(weights_path(run))
    again = final.load_or_test(items["fp32"], device=CPU, **QUIET)
    assert again.pred.tolist() == out["fp32"].pred.tolist()
    with pytest.raises(FileNotFoundError, match="weights"):
        final.load_or_test(items["fp32"], retrain=True, device=CPU, **QUIET)


def test_scores_table_and_differences(tiny_cfg, monkeypatch):
    monkeypatch.setattr("part_b.src.data.load_articles",
                        lambda cfg: type("A", (), {"classes": ["A", "B", "C"]})())
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 600)
    noisy = lambda p, s: np.where(np.random.default_rng(s).random(len(y)) < p, y,
                                  np.random.default_rng(s + 100).integers(0, 3, len(y)))
    items = []
    for group, p in (("good", 0.95), ("weak", 0.5), ("good again", 0.95)):
        for s in range(2):
            name = f"{group.replace(' ', '_')}_{s}"
            write_test(tiny_cfg, name, y, noisy(p, s + (10 if "again" in group else 0)))
            items.append({"name": name, "group": group})
    table, classes = final.test_table(tiny_cfg, items, part_a=False)
    assert classes == ["A", "B", "C"] and len(table) == 600
    g = final.groups(items, part_a=False)
    assert g == {"good": ["good_0", "good_1"], "weak": ["weak_0", "weak_1"],
                 "good again": ["good_again_0", "good_again_1"]}
    scores = final.scores_table(table, g, 3, n=200)
    assert scores.loc["good", "test macro-F1"] > scores.loc["weak", "test macro-F1"]
    assert scores.loc["good", "seeds"] == 2
    lo, hi = map(float, scores.loc["good", "95% interval"].split(" - "))
    assert lo <= scores.loc["good", "test macro-F1"] <= hi
    d = final.differences(table, g, [("good", "weak"), ("good", "good again")], 3, n=200)
    assert d.iloc[0]["real"] and d.iloc[0]["difference (points)"] > 0
    assert not d.iloc[1]["real"]                    # the same quality: the interval holds 0


def test_test_table_refuses_different_labels(tiny_cfg, monkeypatch):
    monkeypatch.setattr("part_b.src.data.load_articles",
                        lambda cfg: type("A", (), {"classes": ["A", "B", "C"]})())
    write_test(tiny_cfg, "a", [0, 1, 2], [0, 1, 2])
    write_test(tiny_cfg, "b", [0, 1, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="different articles or labels"):
        final.test_table(tiny_cfg, [{"name": "a", "group": "a"}, {"name": "b", "group": "b"}],
                         part_a=False)


def test_median_pass_skips_warm_up_and_takes_the_median():
    calls = []
    seconds = benchmark.median_pass(lambda b: calls.append(b), [1, 2, 3], CPU, warmup=2,
                                    repeats=3)
    assert len(calls) == 3 * 5 and seconds >= 0
    assert benchmark.chunks(list(range(5)), 2) == [[0, 1], [2, 3], [4]]


def test_speed_of_a_transformer_and_of_a_part_a_rnn(tiny_cfg, more_articles, monkeypatch,
                                                    tmp_path):
    from part_b.src.runs import train_and_save
    from src.models import RNNClassifier

    monkeypatch.setattr("part_b.src.data.load_articles", lambda cfg: more_articles)
    cfg = {**tiny_cfg, "latency_texts": 12, "latency_repeats": 2,
           "latency_warmup": 1, "latency_batch_sizes": [1, 8]}
    run = {**cfg, "lr": 5e-3, "max_epochs": 1}
    train_and_save(run, CPU, **QUIET)
    texts = benchmark.bench_texts(cfg, cfg["latency_texts"])
    assert len(texts) == 12
    vocab = ["<pad>", "<unk>", "politics", "vote", "travel", "food"]
    net = RNNClassifier(len(vocab), 3, "lstm", 8, 6, 2, True, 0.5, "last")
    path = tmp_path / "lstm.pt"
    torch.save({"model": net.state_dict(), "vocab": vocab, "classes": ["A", "B", "C"],
                "config": {"cell_type": "lstm", "hidden_size": 6, "num_layers": 2,
                           "bidirectional": True, "dropout": 0.5, "pooling": "last",
                           "max_len": 64, "lowercase": True, "remove_stopwords": False}}, path)
    loaded, stoi, c = benchmark.load_rnn(path)
    assert benchmark.rnn_tokenizer(stoi, c)("Politics, travel and cats") == [2, 1, 4, 1, 1]   # "," and unknown words -> <unk>
    items = [{"model": "LSTM", "version": "FP32", "kind": "rnn", "path": path},
             {"model": "tiny", "version": "INT8", "kind": "transformer", "cfg": run,
              "method": "int8", "level": 0.0}]
    for item in items:
        rows = benchmark.measure(item, cfg, CPU, texts, **QUIET)
        assert [r["batch_size"] for r in rows] == [1, 8]
        assert [r["texts"] for r in rows] == [12, 12]                # the same texts
        # one at a time there is no padding, in a batch there can be
        assert rows[0]["tokens_per_article"] == rows[0]["padded_tokens_per_article"]
        assert rows[1]["padded_tokens_per_article"] >= rows[1]["tokens_per_article"]
        assert rows[0]["tokens_per_article"] == rows[1]["tokens_per_article"]
        assert all(r["ms_per_article"] > 0 and r["size_mb"] >= 0 for r in rows)
        assert rows[0]["threads"] == cfg["cpu_threads"]
        benchmark.save_rows(cfg, rows)
    saved = benchmark.load_benchmark(cfg)
    assert len(saved) == 4 and benchmark.is_done(cfg, items[0], "cpu")
    assert not benchmark.is_done(cfg, items[0], "cuda")
    benchmark.save_rows(cfg, rows)                  # the same rows again replace the old ones
    assert len(benchmark.load_benchmark(cfg)) == 4


def test_the_speed_plan(monkeypatch):
    monkeypatch.setattr("part_b.src.final.part_a_runs", lambda: pd.DataFrame(
        {"network": ["GRU", "GRU", "LSTM"], "run_name": ["g42", "g1", "l42"],
         "seed": [42, 1, 42]}))
    run = {"model": "roberta-base"}
    finals = [{"name": "r42", "group": "RoBERTa", "cfg": run, "method": "fp32", "level": 0.0},
              {"name": "r1", "group": "RoBERTa", "cfg": run, "method": "fp32", "level": 0.0},
              {"name": "n42", "group": "student with no teacher", "cfg": run,
               "method": "fp32", "level": 0.0},
              {"name": "r42_fp16", "group": "RoBERTa, FP16", "cfg": run, "method": "fp16",
               "level": 0.0},
              {"name": "r42_int8", "group": "RoBERTa, INT8", "cfg": run, "method": "int8",
               "level": 0.0},
              {"name": "r42_prune0.1", "group": "RoBERTa, pruned 10%", "cfg": run,
               "method": "prune", "level": 0.1}]
    plan = benchmark.bench_plan({}, None, finals)
    got = [(p["model"], p["version"], tuple(p["devices"])) for p in plan]
    assert got == [("GRU (Part A)", "FP32", ("cpu", "cuda")),
                   ("LSTM (Part A)", "FP32", ("cpu", "cuda")),
                   ("RoBERTa", "FP32", ("cpu", "cuda")),
                   ("RoBERTa", "FP16", ("cuda",)),
                   ("RoBERTa", "INT8", ("cpu",)),
                   ("RoBERTa", "pruned 10%", ("cpu", "cuda"))]
    assert plan[0]["path"].name == "g42.pt"
