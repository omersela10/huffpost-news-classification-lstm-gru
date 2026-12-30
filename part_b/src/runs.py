"""Runs: a name for each setting, a row in runs.csv, and load-or-train (as in Part A).

A run that is already in runs.csv is loaded, never trained again (unless retrain=True), so
the notebooks and the paper always use the same runs. Files of a run:
    <results_dir>/runs.csv                       one row per run
    <results_dir>/history/<run>.csv              scores after every epoch
    <results_dir>/predictions/val/<run>.csv      validation predictions and logits
    <weights_dir>/<run>/                         FP16 weights + tokenizer (git-ignored)
Quick runs go to <results_dir>/quick/ and <weights_dir>/quick/ (git-ignored).
"""

import csv
import os
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from part_b.src.config import DEFAULT_CONFIG, ROOT, load_config, resolve
from part_b.src.models import short_name

# Settings that make one run different from another (they are in its name and its row).
RUN_KEYS = ["model", "lr", "batch_size", "max_epochs", "patience", "warmup_ratio",
            "weight_decay", "dropout", "max_len", "head_only", "use_description", "amp",
            "seed", "quick", "quick_fraction", "quick_epochs",
            "layers", "teacher", "kd_alpha", "kd_temperature"]
# Short names for the settings in a run name.
SHORT = {"lr": "lr", "batch_size": "bs", "max_epochs": "ep", "patience": "pat",
         "warmup_ratio": "wu", "weight_decay": "wd", "dropout": "do", "max_len": "len",
         "use_description": "desc", "amp": "amp", "quick_fraction": "qf", "quick_epochs": "qep",
         "kd_alpha": "a", "kd_temperature": "T"}
# Text columns of runs.csv: read as text, so a git commit like "0123456" stays as it is.
TEXT_COLUMNS = ["run_name", "model", "teacher", "device", "git_commit", "timestamp"]
RESULT_COLUMNS = ["epochs_run", "best_epoch", "val_macro_f1", "val_accuracy", "val_loss",
                  "seconds_per_epoch", "trainable_params", "total_params", "fp16_flips",
                  "weights_mb", "device", "git_commit", "timestamp"]
COLUMNS = ["run_name"] + RUN_KEYS + RESULT_COLUMNS


def run_name(cfg: dict, base: dict | None = None) -> str:
    """bert_s42, roberta_lr3e-05_s1, bert_head_s42, roberta_L6_a0.1_T2_s42 ... Only settings
    that differ from the base config are named, plus the model and the seed, so names stay
    short and stable. The teacher is not in the name: a student of another teacher with the
    same name is caught by load_or_train."""
    base = base or load_config(DEFAULT_CONFIG)
    parts = [short_name(cfg["model"])]
    if cfg["head_only"]:
        parts.append("head")
    if cfg["layers"]:
        parts.append(f"L{cfg['layers']}")
    for key in RUN_KEYS:
        if key in ("model", "seed", "head_only", "quick") or key not in SHORT:
            continue
        if cfg[key] != base[key] and not (key.startswith("quick_") and not cfg["quick"]):
            value = cfg[key]
            parts.append(f"{SHORT[key]}{value:g}" if isinstance(value, float) else
                         f"{SHORT[key]}{value}")
    parts.append(f"s{cfg['seed']}")
    if cfg["quick"]:
        parts.append("quick")
    return "_".join(parts)


def results_dir(cfg: dict) -> Path:
    folder = resolve(cfg["results_dir"])
    return folder / "quick" if cfg["quick"] else folder


def weights_path(cfg: dict) -> Path:
    folder = resolve(cfg["weights_dir"])
    return (folder / "quick" if cfg["quick"] else folder) / run_name(cfg)


def load_runs(cfg: dict) -> pd.DataFrame:
    """runs.csv. Rows saved before a setting existed get its base value (e.g. older runs
    have no teacher)."""
    path = results_dir(cfg) / "runs.csv"
    if not path.is_file():
        return pd.DataFrame(columns=COLUMNS)
    runs = pd.read_csv(path, encoding="utf-8", dtype={c: str for c in TEXT_COLUMNS},
                       keep_default_na=False)
    base = load_config(DEFAULT_CONFIG)
    for key in RUN_KEYS:
        if key not in runs.columns:
            runs[key] = base[key]
    return runs


def save_row(cfg: dict, row: dict) -> None:
    """Add the run's row to runs.csv, replacing an older row of the same run."""
    path = results_dir(cfg) / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    runs = load_runs(cfg)
    runs = runs[runs.run_name != row["run_name"]]
    runs = pd.concat([runs, pd.DataFrame([row])[COLUMNS]], ignore_index=True)
    runs.to_csv(path, index=False, encoding="utf-8", lineterminator="\n",
                quoting=csv.QUOTE_MINIMAL)


def git_commit() -> str:
    """The commit the code ran from ('' when git is not there, e.g. in the submission ZIP)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def train_and_save(cfg: dict, device, log=print) -> dict:
    """Train one run and write all its files. Returns its row."""
    from part_b.src.data import load_articles
    from part_b.src.train import final_eval, fit, fp16_flips, free, predictions_frame, \
        save_fp16, evaluate

    name = run_name(cfg)
    log(f"training {name} on {device}")
    out = fit(cfg, load_articles(cfg), device, log)
    val = final_eval(out["net"], out["val_loader"], device)
    folder = weights_path(cfg)
    weights_mb = save_fp16(out["net"], out["tokenizer"], folder)
    flips = fp16_flips(folder, out["val_loader"], val, device)
    s = evaluate(val)

    res = results_dir(cfg)
    for sub in ("history", "predictions/val"):
        (res / sub).mkdir(parents=True, exist_ok=True)
    out["history"].to_csv(res / "history" / f"{name}.csv", index=False, lineterminator="\n")
    predictions_frame(val).to_csv(res / "predictions" / "val" / f"{name}.csv", index=False,
                                  lineterminator="\n")
    h = out["history"]
    row = {"run_name": name, **{k: cfg[k] for k in RUN_KEYS},
           "epochs_run": len(h), "best_epoch": out["best_epoch"],
           "val_macro_f1": round(s["macro_f1"], 4), "val_accuracy": round(s["accuracy"], 4),
           "val_loss": round(s["loss"], 4),
           "seconds_per_epoch": round(float(h.train_seconds.mean()), 1),
           "trainable_params": out["trainable_params"], "total_params": out["total_params"],
           "fp16_flips": round(flips, 5), "weights_mb": round(weights_mb, 1),
           "device": str(device), "git_commit": git_commit(),
           "timestamp": datetime.now().isoformat(timespec="seconds")}
    save_row(cfg, row)
    del out
    free(device)
    log(f"{name}: val macro-F1 {row['val_macro_f1']:.4f}, best epoch {row['best_epoch']}, "
        f"FP16 changed {flips:.2%} of the predictions")
    return row


def same_settings(row: dict, cfg: dict) -> list[str]:
    """The run settings in which a saved row and cfg differ (empty: the same run)."""
    def norm(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    return [k for k in RUN_KEYS if norm(row[k]) != norm(cfg[k])]


def load_or_train(cfg: dict, retrain: bool = False, device=None, log=print,
                  need_weights: bool = False) -> dict:
    """The run's row: loaded from runs.csv if it is there, else trained first.

    need_weights: the run's weights must be on this PC too (runs.csv is in git, the weights
    are not). If they are missing, it stops and says so, rather than training again unasked.
    """
    from part_b.src.train import pick_device

    runs = load_runs(cfg)
    found = runs[runs.run_name == run_name(cfg)]
    if len(found) and not retrain:
        row = {k: (v.item() if hasattr(v, "item") else v)
               for k, v in found.iloc[0].to_dict().items()}
        differ = same_settings(row, cfg)
        if differ:
            raise ValueError(f"runs.csv has a run named {row['run_name']} with other settings "
                             f"({', '.join(differ)}). Give this setting a new name.")
        if need_weights and not (weights_path(cfg) / "config.json").is_file():
            raise FileNotFoundError(
                f"run {row['run_name']} is in runs.csv but its weights are not in "
                f"{weights_path(cfg)}. Download them (README) or train again with retrain=True.")
        return row
    return train_and_save(cfg, device or pick_device("auto"), log)


def load_history(cfg: dict, name: str) -> pd.DataFrame:
    """Scores after every epoch of a saved run."""
    return pd.read_csv(results_dir(cfg) / "history" / f"{name}.csv", encoding="utf-8")
