"""part_b/src/sweep.py and scripts/sweep.py: which runs, in which order (no training)."""

import sys

import pytest

from part_b.src import runs as runs_mod
from part_b.src import sweep
from part_b.src.config import ROOT, load_config
from part_b.src.runs import load_runs, run_name

sys.path.insert(0, str(ROOT / "part_b" / "scripts"))
import sweep as sweep_script  # noqa: E402  (part_b/scripts/sweep.py)


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c.update(results_dir=str(tmp_path / "results"), weights_dir=str(tmp_path / "weights"))
    return c


def save(cfg, run, f1):
    row = {c: 0 for c in runs_mod.COLUMNS} | {k: run[k] for k in runs_mod.RUN_KEYS} | {
        "run_name": run_name(run), "val_macro_f1": f1}
    runs_mod.save_row(cfg, row)


def test_the_plan(cfg):
    lr = sweep.lr_runs(cfg)
    assert [run_name(r) for r in lr] == ["bert_s42", "bert_lr3e-05_s42", "bert_lr5e-05_s42",
                                         "roberta_s42", "roberta_lr3e-05_s42",
                                         "roberta_lr5e-05_s42"]
    head = sweep.head_runs(cfg)
    assert [run_name(r) for r in head] == ["bert_head_lr0.001_s42", "roberta_head_lr0.001_s42"]
    assert all(r["head_only"] for r in head) and not any(r["head_only"] for r in lr)


def test_seeds_wait_for_every_learning_rate_run(cfg):
    cfg.update(lrs_lower=[])
    for r in sweep.lr_runs(cfg)[:-1]:                     # one RoBERTa run still missing
        save(cfg, r, 0.7)
    with pytest.raises(ValueError, match="roberta_lr5e-05_s42"):
        sweep.seed_runs(cfg)


def test_seeds_use_each_models_best_learning_rate(cfg):
    scores = {"bert_s42": 0.76, "bert_lr3e-05_s42": 0.78, "bert_lr5e-05_s42": 0.77,
              "roberta_s42": 0.79, "roberta_lr3e-05_s42": 0.78, "roberta_lr5e-05_s42": 0.75,
              "roberta_lr1e-05_s42": 0.785}                # one step lower, not better
    for _ in range(2):                                    # the lower step appears after the grid
        for r in sweep.lr_runs(cfg):
            if run_name(r) not in set(load_runs(cfg).run_name):
                save(cfg, r, scores[run_name(r)])
    assert sweep.best_lr(cfg, "bert-base-uncased") == 3e-5
    assert sweep.best_lr(cfg, "roberta-base") == 2e-5
    assert [run_name(r) for r in sweep.seed_runs(cfg)] == [
        "bert_lr3e-05_s1", "bert_lr3e-05_s2", "roberta_s1", "roberta_s2"]
    for r in sweep.seed_runs(cfg):
        save(cfg, r, 0.7)
    best = sweep.best_runs(cfg)
    assert sorted(best.run_name) == sorted(["bert_lr3e-05_s42", "bert_lr3e-05_s1",
                                            "bert_lr3e-05_s2", "roberta_s42", "roberta_s1",
                                            "roberta_s2"])


def test_the_edge_is_extended_while_it_improves(cfg):
    cfg.update(lrs_lower=[1e-5, 5e-6], lrs_higher=[8e-5, 1e-4])
    bert, roberta = cfg["models"]
    scores = {2e-5: 0.70, 3e-5: 0.75, 5e-5: 0.78, 8e-5: 0.79, 1e-4: 0.77,   # up: stops at 1e-4
              1e-5: 0.80, 5e-6: 0.81}

    def fill(model, lrs_scores):
        for lr in sweep.model_lrs(cfg, model):
            name = run_name(sweep._lr_run(cfg, model, lr))
            if name not in set(load_runs(cfg).run_name):
                save(cfg, sweep._lr_run(cfg, model, lr), lrs_scores[lr])
                return True
        return False

    up = {**scores, 1e-5: 0, 5e-6: 0}
    while fill(bert, up):
        pass
    assert sweep.model_lrs(cfg, bert) == [2e-5, 3e-5, 5e-5, 8e-5, 1e-4]
    assert sweep.best_lr(cfg, bert) == 8e-5

    down = {**scores, 2e-5: 0.79}                         # down to the end of lrs_lower
    while fill(roberta, down):
        pass
    assert sweep.model_lrs(cfg, roberta) == [5e-6, 1e-5, 2e-5, 3e-5, 5e-5]
    assert sweep.best_lr(cfg, roberta) == 5e-6
    assert [run_name(r) for r in sweep.seed_runs(cfg)] == [
        "bert_lr8e-05_s1", "bert_lr8e-05_s2", "roberta_lr5e-06_s1", "roberta_lr5e-06_s2"]


def test_seeds_wait_for_an_extra_step(cfg):
    for r in sweep.lr_runs(cfg):
        best = 2e-5 if r["model"] == "roberta-base" else 3e-5
        save(cfg, r, 0.8 if r["lr"] == best else 0.7)    # RoBERTa: the lowest wins, 1e-5 next
    assert "roberta_lr1e-05_s42" in [run_name(r) for r in sweep.lr_runs(cfg)]
    with pytest.raises(ValueError, match="roberta_lr1e-05_s42"):
        sweep.seed_runs(cfg)


def test_a_stage_can_be_planned_from_given_runs_only(cfg):
    for r in sweep.lr_runs(cfg):
        save(cfg, r, 0.8 if r["lr"] == 2e-5 else 0.7)    # saved: the lowest wins, 1e-5 next
    assert len(sweep.stage_runs(cfg, "lr")) == 8
    none = load_runs(cfg).iloc[:0]                        # as before any run is trained again
    assert [run_name(r) for r in sweep.stage_runs(cfg, "lr", none)] == [
        run_name(r) for r in sweep.lr_runs(cfg, none)]
    assert len(sweep.stage_runs(cfg, "lr", none)) == 6


def test_head_only_runs_are_never_the_best_learning_rate(cfg):
    cfg.update(lrs_lower=[])
    for r in sweep.lr_runs(cfg):
        save(cfg, r, 0.7)
    for r in sweep.head_runs(cfg):
        save(cfg, r, 0.99)                                # even if it scored higher
    assert sweep.best_lr(cfg, "bert-base-uncased") in cfg["lrs"]


def test_a_tie_is_broken_the_same_way_every_time(cfg):
    cfg.update(lrs_lower=[], lrs_higher=[])
    for r in sweep.lr_runs(cfg):
        save(cfg, r, 0.7)
    assert sweep.best_lr(cfg, "bert-base-uncased") == 2e-5   # the lowest of the tied


def test_unknown_stage(cfg):
    with pytest.raises(ValueError, match="unknown stage"):
        sweep.stage_runs(cfg, "nope")


def test_script_skips_done_runs_and_goes_on_after_a_failure(cfg, monkeypatch, capsys):
    trained = []

    def fake(run, device=None, log=print, **kw):
        trained.append(run_name(run))
        if run_name(run) == "bert_lr3e-05_s42":
            raise RuntimeError("CUDA out of memory")
        save(cfg, run, 0.7)
        return {"val_macro_f1": 0.7}

    cfg.update(lrs_lower=[])                              # all tie, so no extra step here
    save(cfg, sweep.lr_runs(cfg)[0], 0.7)                 # bert_s42 is already done
    monkeypatch.setattr(sweep_script, "load_or_train", fake)
    monkeypatch.setattr(sweep_script, "load_config", lambda *a, **k: cfg)
    code = sweep_script.main(["--stages", "lr", "--device", "cpu"])
    out = capsys.readouterr().out
    assert code == 1 and "FAILED runs: bert_lr3e-05_s42" in out
    assert "bert_s42" not in trained and len(trained) == 5   # the failure did not stop it
    assert len(load_runs(cfg)) == 5


def test_script_trains_the_extra_step_in_the_same_run(cfg, monkeypatch, capsys):
    trained = []

    def fake(run, device=None, log=print, **kw):
        trained.append(run_name(run))
        if run["model"] == "roberta-base":
            f1 = {1e-5: 0.81, 2e-5: 0.8}.get(run["lr"], 0.7)  # the lowest wins, then 1e-5 better
        else:
            f1 = 0.75 if run["lr"] == 3e-5 else 0.7
        save(cfg, run, f1)
        return {"val_macro_f1": f1}

    monkeypatch.setattr(sweep_script, "load_or_train", fake)
    monkeypatch.setattr(sweep_script, "load_config", lambda *a, **k: cfg)
    assert sweep_script.main(["--stages", "lr", "seeds", "--device", "cpu"]) == 0
    assert trained[6] == "roberta_lr1e-05_s42"
    assert "roberta_lr1e-05_s1" in trained and "roberta_s1" not in trained


def test_script_reports_the_seeds_it_cannot_plan_after_a_failure(cfg, monkeypatch, capsys):
    def fake(run, device=None, log=print, **kw):
        if run_name(run) == "bert_lr3e-05_s42":
            raise RuntimeError("CUDA out of memory")
        save(cfg, run, 0.8 if run["lr"] == 3e-5 else 0.7)
        return {"val_macro_f1": 0.7}

    monkeypatch.setattr(sweep_script, "load_or_train", fake)
    monkeypatch.setattr(sweep_script, "load_config", lambda *a, **k: cfg)
    assert sweep_script.main(["--device", "cpu"]) == 1           # no crash
    out = capsys.readouterr().out
    assert "[seeds] skipped" in out and "FAILED runs: bert_lr3e-05_s42" in out


def test_dry_run_trains_nothing(cfg, monkeypatch, capsys):
    monkeypatch.setattr(sweep_script, "load_or_train",
                        lambda *a, **k: pytest.fail("a dry run must not train"))
    monkeypatch.setattr(sweep_script, "load_config", lambda *a, **k: cfg)
    assert sweep_script.main(["--dry-run", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert out.count("to train") == 8 and "[seeds] later" in out
