"""The final models on the test part, scored once.

The models were chosen on validation only (src/sweep.py). Here each network's base run and best
run, each with its 3 seeds, are scored on the test part, next to a TF-IDF baseline. Nothing is
chosen from these scores.

The test predictions are saved (results/test/), so a notebook shows them on any PC in seconds.
Scoring again needs the checkpoints, a run whose checkpoint is missing is trained again.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import sweep
from src.categories import baseline_model
from src.dataset import DATA_KEYS, prepare_data, resolve
from src.eda import add_tokens
from src.evaluate import predict
from src.experiments import run_or_load, saved_row
from src.train import build_model, get_device, make_loaders

NETWORKS = ("gru", "lstm")
BASELINE = "tfidf_baseline"


def out_dir(quick: bool = False) -> Path:
    return resolve(sweep.QUICK["results_dir"] if quick else "results") / "test"


def final_runs(quick: bool = False) -> pd.DataFrame:
    """The runs to score: for each network the base run and the best run of the experiments
    (chosen on validation), each with its seeds. Loads the experiments (trains them in QUICK
    mode when they are not saved yet). One row per run, with its config."""
    rows = []
    for net in NETWORKS:
        configs, results = sweep.run_steps(net, quick=quick)
        table = sweep.sweep_table(configs, results).set_index("run_name")
        best = sweep.best_run(table[~table.parameter.isin(["seed", "final seed"])].reset_index())
        for group, start in (("base", sweep.run_name(net, quick=quick)), ("best", best)):
            for name in [start, *sweep.final_seed_configs(configs[start][2])]:
                cfg = configs[name][2]
                rows.append({"network": net.upper(), "group": group, "run_name": name,
                             "seed": cfg["seed"], "settings": sweep.describe(configs[start][2]),
                             "val macro-F1": table.loc[name, "val macro-F1"],
                             "val accuracy": table.loc[name, "val accuracy"], "config": cfg})
    return pd.DataFrame(rows)


def checkpoint_path(cfg: dict) -> Path:
    return resolve(cfg["checkpoint_dir"]) / f"{cfg['run_name']}.pt"


def _data_key(cfg: dict) -> tuple:
    # the seed only changes the data in QUICK mode (it picks the sample)
    return tuple(cfg[k] for k in DATA_KEYS if k != "seed" or cfg["quick"])


def score_run(cfg: dict, cache: dict, retrain: bool = False) -> dict:
    """Validation and test predictions of one run, from its checkpoint (trained first when the
    checkpoint is missing or retrain is true)."""
    # the full base run of seed 42 is the pilot run and is not trained again (as in src/sweep.py)
    pilot = cfg["run_name"] == sweep.run_name(cfg["cell_type"]) and not cfg["quick"]
    if (retrain and not pilot) or not checkpoint_path(cfg).exists():
        run_or_load(cfg, retrain=True)
    key = _data_key(cfg)
    if key not in cache:
        cache[key] = prepare_data(cfg)
    data = cache[key]
    checkpoint = torch.load(checkpoint_path(cfg), map_location="cpu", weights_only=False)
    model, _ = build_model(cfg, data)
    model.load_state_dict(checkpoint["model"])
    device = get_device(cfg["device"])
    loaders = make_loaders(data, cfg["batch_size"], cfg["seed"])
    out = {"classes": data.classes}
    for part in ("val", "test"):
        pred, true = predict(model.to(device), loaders[part], device)
        out[part] = pd.DataFrame({"row_id": data.frame.loc[data.frame.split == part, "row_id"].to_numpy(),
                                  "label": true, "pred": pred})
    return out


def baseline_predictions(cfg: dict, cache: dict) -> pd.DataFrame:
    """The TF-IDF + linear SVM baseline (the one of the split notebook), trained on the
    train part of the same data, on the test part."""
    key = _data_key(cfg)
    if key not in cache:
        cache[key] = prepare_data(cfg)
    data = cache[key]
    df = add_tokens(data.frame[data.frame.split.isin(["train", "test"])])
    index = {c: i for i, c in enumerate(data.classes)}
    train, test = df[df.split == "train"], df[df.split == "test"]
    model = baseline_model().fit(list(train.tokens), train.label)
    return pd.DataFrame({"row_id": test.row_id.to_numpy(), "label": test.label.map(index).to_numpy(),
                         "pred": pd.Series(model.predict(list(test.tokens))).map(index).to_numpy()})


def score_all(runs: pd.DataFrame, quick: bool = False, retrain: bool = False, reuse: bool = True,
              verbose: bool = True) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Test predictions of every run and of the baseline (one column each, by row_id), the class
    names, and the validation scores found again from the checkpoints. Loaded when saved and
    reuse is true (and retrain false), otherwise scored from the checkpoints and saved."""
    folder = out_dir(quick)
    files = {"pred": folder / "predictions.csv", "classes": folder / "classes.json",
             "check": folder / "val_check.csv"}
    if reuse and not retrain and all(p.exists() for p in files.values()):
        saved = pd.read_csv(files["pred"])
        if set(runs.run_name) | {BASELINE} <= set(saved.columns):
            return (saved, json.loads(files["classes"].read_text(encoding="utf-8")),
                    pd.read_csv(files["check"]))
    cache, columns, checks, classes = {}, [], [], None
    unique = runs.drop_duplicates("run_name")      # the best run can be the base run
    for _, row in unique.iterrows():
        if verbose:
            print(f"scoring {row.run_name}", flush=True)
        out = score_run(row.config, cache, retrain)
        classes = classes or out["classes"]
        if out["classes"] != classes:
            raise ValueError(f"{row.run_name} has other classes than the other runs")
        columns.append(out["test"].set_index("row_id").rename(columns={"pred": row.run_name}))
        val = out["val"]
        checks.append({"run_name": row.run_name, "val macro-F1 saved": float(saved_row(row.config)["val_macro_f1"]),   # after a retrain too
                       "val macro-F1 again": round(macro_f1(val.label, val.pred, len(classes)), 4)})
    if verbose:
        print("scoring the TF-IDF baseline", flush=True)
    base = baseline_predictions(unique.config.iloc[0], cache).set_index("row_id")
    columns.append(base.rename(columns={"pred": BASELINE}))
    # in QUICK mode every seed has its own sample, so the runs can cover different rows
    table = columns[0]
    for c in columns[1:]:
        table = table.combine_first(c)
    table = table[["label", *unique.run_name, BASELINE]].reset_index().astype("Int64")
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(files["pred"], index=False, lineterminator="\n")
    files["classes"].write_text(json.dumps(classes), encoding="utf-8")
    check = pd.DataFrame(checks)
    check.to_csv(files["check"], index=False, lineterminator="\n")
    return table, classes, check


def macro_f1(y_true, y_pred, k: int) -> float:
    """Macro-F1 from a confusion count (fast, for the bootstrap). A class with no true and no
    predicted example counts as 0, as in sklearn with zero_division=0."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp, size = np.diag(cm), cm.sum(0) + cm.sum(1)
    return float(np.mean(np.divide(2 * tp, size, out=np.zeros(k), where=size > 0)))


def test_scores(pred: pd.DataFrame, columns: list[str], k: int) -> pd.DataFrame:
    """Test macro-F1 and accuracy of every column (on the rows it covers)."""
    rows = []
    for c in columns:
        part = pred[["label", c]].dropna()
        rows.append({"run_name": c, "test macro-F1": round(macro_f1(part.label, part[c], k), 4),
                     "test accuracy": round(float((part.label == part[c]).mean()), 4),
                     "test examples": len(part)})
    return pd.DataFrame(rows)


def bootstrap(pred: pd.DataFrame, groups: dict[str, list[str]], k: int, n: int = 1000,
              seed: int = 0, resample_runs: bool = True) -> pd.DataFrame:
    """Mean test macro-F1 of each group of runs on n resamples. Every resample draws the test
    examples with replacement (which news are in the test part) and, with resample_runs, the runs
    of each group with replacement too (which seeds were trained). The spread shows how much the
    score depends on both. One column per group, one row per resample."""
    cols = list(dict.fromkeys(c for names in groups.values() for c in names))   # a run can be in 2 groups
    part = pred[["label", *cols]].dropna()
    y = part.label.to_numpy(dtype=int)
    preds = {c: part[c].to_numpy(dtype=int) for c in cols}
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        pick = {g: rng.choice(names, len(names)) if resample_runs else names for g, names in groups.items()}
        rows.append({g: np.mean([macro_f1(y[idx], preds[c][idx], k) for c in pick[g]])
                     for g in groups})
    return pd.DataFrame(rows)


def class_f1(pred: pd.DataFrame, column: str, k: int) -> np.ndarray:
    """F1 of every class (not rounded) of one column, on the rows it covers."""
    part = pred[["label", column]].dropna()
    y, p = part.label.to_numpy(dtype=int), part[column].to_numpy(dtype=int)
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, size = np.diag(cm), cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, size, out=np.zeros(k), where=size > 0)


def interval(values: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """The middle `level` share of the values (a percentile interval)."""
    tail = (1 - level) / 2
    return float(values.quantile(tail)), float(values.quantile(1 - tail))
