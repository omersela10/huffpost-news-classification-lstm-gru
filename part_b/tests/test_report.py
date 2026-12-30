"""part_b/src/report.py: the fine-tuning tables and the teacher choice (fake runs)."""

import pytest

from part_b.src import report, sweep
from part_b.src import runs as runs_mod
from part_b.src.config import load_config
from part_b.src.runs import load_runs, run_name

SCORES = {"bert_s42": 0.770, "bert_lr3e-05_s42": 0.780, "bert_lr5e-05_s42": 0.775,
          "roberta_s42": 0.790, "roberta_lr3e-05_s42": 0.785, "roberta_lr5e-05_s42": 0.760,
          "roberta_lr1e-05_s42": 0.784,
          "bert_head_lr0.001_s42": 0.60, "roberta_head_lr0.001_s42": 0.55,
          "bert_lr3e-05_s1": 0.782, "bert_lr3e-05_s2": 0.778,
          "roberta_s1": 0.786, "roberta_s2": 0.788}


@pytest.fixture
def filled(tmp_path):
    cfg = load_config()
    cfg.update(results_dir=str(tmp_path / "results"), weights_dir=str(tmp_path / "weights"))
    for r in sweep.lr_runs(cfg) + sweep.head_runs(cfg):
        save(cfg, r)
    for r in sweep.lr_runs(cfg):                          # the extra step below the lowest
        if run_name(r) not in set(load_runs(cfg).run_name):
            save(cfg, r)
    for r in sweep.seed_runs(cfg):
        save(cfg, r)
    return cfg, load_runs(cfg)


def save(cfg, run):
    name = run_name(run)
    total = 110_000_000
    row = {c: 0 for c in runs_mod.COLUMNS} | {k: run[k] for k in runs_mod.RUN_KEYS} | {
        "run_name": name, "val_macro_f1": SCORES[name], "val_accuracy": SCORES[name] + 0.01,
        "best_epoch": 2, "epochs_run": 3, "seconds_per_epoch": 600.0,
        "trainable_params": 600_000 if run["head_only"] else total, "total_params": total}
    runs_mod.save_row(cfg, row)


def test_lr_table(filled):
    cfg, runs = filled
    t = report.lr_table(cfg, runs)
    assert list(t.index) == ["bert", "roberta"] and list(t.columns) == ["1e-05", "2e-05", "3e-05", "5e-05"]
    assert t.loc["bert", "1e-05"] == "" and t.loc["roberta", "1e-05"] == "0.7840 (2)"
    assert t.loc["bert", "3e-05"] == "0.7800 (2)"


def test_seeds_table_mean_and_spread(filled):
    cfg, runs = filled
    t = report.seeds_table(cfg, runs)
    assert t.loc["bert", "lr"] == "3e-05" and t.loc["roberta", "lr"] == "2e-05"
    assert (t.seeds == 3).all()
    assert t.loc["bert", "val macro-F1 mean"] == pytest.approx(0.78, abs=1e-4)
    assert t.loc["roberta", "val macro-F1 std"] == pytest.approx(0.002, abs=1e-4)
    assert t.loc["bert", "min per epoch"] == 10.0


def test_head_table(filled):
    cfg, runs = filled
    t = report.head_table(cfg, runs)
    assert t.loc[("bert", "head only"), "val macro-F1"] == 0.60
    assert t.loc[("bert", "all layers"), "val macro-F1"] == 0.78    # its best lr, seed 42
    assert t.loc[("roberta", "head only"), "share trained"] == "0.5%"


def test_teacher_is_the_best_mean_and_its_first_seed(filled):
    cfg, runs = filled
    t = report.choose_teacher(cfg, runs)
    assert t["model"] == "roberta-base" and t["lr"] == 2e-5 and type(t["lr"]) is float
    assert t["run_name"] == "roberta_s42"                 # not the luckiest seed
    assert t["margin"] == pytest.approx(0.788 - 0.780, abs=1e-4)


def test_compare_table_side_by_side(filled):
    cfg, runs = filled
    t = report.compare_table(cfg, runs, {"bert-base-uncased": 30522, "roberta-base": 50265})
    assert list(t.columns) == ["BERT", "RoBERTa", "how it was chosen"]
    assert t.loc["learning rate", "BERT"] == "3e-05 (tried 2e-05, 3e-05, 5e-05)"
    assert t.loc["learning rate", "RoBERTa"] == "2e-05 (tried 1e-05, 2e-05, 3e-05, 5e-05)"
    assert t.loc["val macro-F1 (seed 42)", "RoBERTa"] == "0.7900"
    assert t.loc["vocabulary size", "RoBERTa"] == "50,265"
    assert t.loc["learning rate", "how it was chosen"].startswith("searched")
    assert t.loc["batch size", "BERT"] == t.loc["batch size", "RoBERTa"] == 32
    assert "vocabulary size" not in report.compare_table(cfg, runs).index


def test_compare_table_says_which_run_is_missing(filled):
    cfg, runs = filled
    with pytest.raises(ValueError, match="roberta_s42"):
        report.compare_table(cfg, runs[runs.run_name != "roberta_s42"])
