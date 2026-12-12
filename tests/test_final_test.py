"""src/final_test.py: scoring the final runs on the test part, on a small fake dataset."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src import final_test as ft
from src import sweep
from tests.test_training import project  # noqa: F401  (the small dataset fixture)


def test_macro_f1_is_sklearns():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 5, 300), rng.integers(0, 4, 300)    # class 4 is never predicted
    assert ft.macro_f1(y, p, 6) == pytest.approx(
        f1_score(y, p, labels=range(6), average="macro", zero_division=0))


def test_bootstrap_is_repeatable_and_centred():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 500)
    pred = pd.DataFrame({"label": y, "good": np.where(rng.random(500) < 0.9, y, (y + 1) % 3),
                         "bad": rng.integers(0, 3, 500)})
    groups = {"good": ["good"], "bad": ["bad"]}
    a, b = ft.bootstrap(pred, groups, 3, n=200), ft.bootstrap(pred, groups, 3, n=200)
    assert a.equals(b) and list(a.columns) == ["good", "bad"] and len(a) == 200
    low, high = ft.interval(a["good"])
    assert low < ft.macro_f1(y, pred.good, 3) < high
    assert (a["good"] > a["bad"]).all()
    shared = ft.bootstrap(pred, {"good": ["good"], "same": ["good"]}, 3, n=50)   # one run in 2 groups
    assert shared["good"].equals(shared["same"])


@pytest.fixture
def small_sweep(project, monkeypatch, tmp_path):  # noqa: F811
    settings = {k: v for k, v in project.items() if k not in ("run_name", "cell_type")}
    monkeypatch.setattr(sweep, "BASE", {**settings, "max_epochs": 2})
    monkeypatch.setattr(sweep, "PLAN", [("hidden_size", [8])])
    monkeypatch.setattr(sweep, "SEEDS", [1])
    monkeypatch.setattr(sweep, "GRID", dict(num_layers=[2], hidden_size=[8], dropout=[0.3]))
    monkeypatch.setattr(sweep, "SCHEDULES", [dict(patience=3)])
    monkeypatch.setattr(sweep, "FINAL_SEEDS", [1])
    monkeypatch.setattr(ft, "out_dir", lambda quick=False: tmp_path / "test_scores")
    return project


def test_scores_every_final_run_and_loads_them_again(small_sweep, monkeypatch):
    runs = ft.final_runs()
    assert list(runs.network.unique()) == ["GRU", "LSTM"]
    assert (runs.groupby(["network", "group"]).size() == 2).all()     # each run with 1 more seed
    pred, classes, check = ft.score_all(runs, verbose=False)
    assert classes == ["LIFE", "POL"]
    assert list(pred.columns) == ["row_id", "label", *runs.run_name.unique(), ft.BASELINE]
    assert pred.notna().all().all()
    # the checkpoints are the saved models: their validation scores come out again
    assert np.allclose(check["val macro-F1 again"], check["val macro-F1 saved"], atol=1e-4)
    scores = ft.test_scores(pred, [*runs.run_name.unique(), ft.BASELINE], len(classes))
    assert scores["test macro-F1"].between(0, 1).all()

    monkeypatch.setattr(ft, "score_run", lambda *a, **k: pytest.fail("should load"))
    again, _, _ = ft.score_all(runs, verbose=False)
    pd.testing.assert_frame_equal(again, pred, check_dtype=False)


def test_a_missing_checkpoint_is_trained_again(small_sweep):
    runs = ft.final_runs()
    cfg = runs.config.iloc[-1]
    ft.checkpoint_path(cfg).unlink()
    out = ft.score_run(cfg, {})
    assert ft.checkpoint_path(cfg).exists()
    assert set(out) == {"classes", "val", "test"} and len(out["test"]) > 0


def test_class_f1_is_sklearns():
    rng = np.random.default_rng(2)
    pred = pd.DataFrame({"label": rng.integers(0, 4, 300), "run": rng.integers(0, 4, 300)})
    assert np.allclose(ft.class_f1(pred, "run", 4),
                       f1_score(pred.label, pred.run, labels=range(4), average=None, zero_division=0))


def test_retrain_trains_the_final_runs_again_but_not_the_pilot_run(small_sweep):
    runs = ft.final_runs()
    times = {r.run_name: ft.checkpoint_path(r.config).stat().st_mtime_ns for r in runs.itertuples()}
    pred, classes, check = ft.score_all(runs, retrain=True, verbose=False)
    for r in runs.drop_duplicates("run_name").itertuples():
        new = ft.checkpoint_path(r.config).stat().st_mtime_ns
        pilot = r.run_name == sweep.run_name(r.config["cell_type"])
        assert (new == times[r.run_name]) == pilot, r.run_name
    # the validation check uses the scores of the new training
    assert np.allclose(check["val macro-F1 again"], check["val macro-F1 saved"], atol=1e-4)


def test_baseline_learns_the_classes_in_the_same_order(small_sweep):
    runs = ft.final_runs()
    pred, classes, _ = ft.score_all(runs, verbose=False)
    scores = ft.test_scores(pred, [ft.BASELINE], len(classes))
    assert scores["test accuracy"].iloc[0] > 0.8      # the tiny classes have their own words
