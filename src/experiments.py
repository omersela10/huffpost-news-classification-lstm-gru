"""Run a series of experiments, or load their saved results.

A run that already exists (its row in results/runs_<cell>.csv, its learning curve in
results/history/ and its tables in results/runs_detail/) is loaded, not trained again, so a
notebook shows the saved results on any PC in seconds. Training happens only for new runs,
for runs that were interrupted before all their files were written, or with retrain=True.
"""

import csv

import pandas as pd

from src.dataset import resolve
from src.evaluate import confusion_table, per_class_report, predict
from src.train import RUN_COLUMNS, make_loaders, train, write_rows_safely

# Logged columns that are results, or that the run sets itself, not settings to compare.
NOT_SETTINGS = {"run_name", "timestamp", "vocab_size", "embedding_coverage", "trainable_params",
                "epochs_run", "best_epoch", "val_macro_f1", "val_accuracy", "test_macro_f1",
                "test_accuracy", "train_seconds", "seconds_per_epoch", "device",
                "freeze_embeddings", "train_oov", "embedding_dim",
                "val_seconds_per_epoch", "gpu_memory_mb"}


def _files(cfg: dict) -> dict:
    out = resolve(cfg["results_dir"])
    name = cfg["run_name"]
    return {"history": out / "history" / f"{name}.csv",
            "confusion": out / "runs_detail" / f"{name}_confusion.csv",
            "per_class": out / "runs_detail" / f"{name}_per_class.csv"}


def saved_row(cfg: dict) -> pd.Series | None:
    runs = load_runs(cfg["results_dir"], cfg["cell_type"])
    if runs.empty:
        return None
    rows = runs[runs.run_name == cfg["run_name"]]
    return rows.iloc[-1] if len(rows) else None


def is_saved(cfg: dict) -> bool:
    """True when every file of the run exists (row, history, both tables)."""
    return saved_row(cfg) is not None and all(p.exists() for p in _files(cfg).values())


def changed_settings(cfg: dict, row: pd.Series) -> list[str]:
    """Settings that differ between the config and a saved run."""
    def same(a, b):
        try:
            return abs(float(a) - float(b)) < 1e-12
        except (TypeError, ValueError):
            return str(a) == str(b)
    return [k for k in RUN_COLUMNS if k not in NOT_SETTINGS and k in cfg and not same(cfg[k], row[k])]


def run_or_load(cfg: dict, data=None, retrain: bool = False, verbose: bool = True) -> dict:
    """Train one named run (or load it). Returns its run row, history and validation tables:
    confusion (% of each true class) and per-class report."""
    if not cfg["run_name"]:
        raise ValueError("experiments need a run_name, so they can be found again")
    files = _files(cfg)
    if is_saved(cfg) and not retrain:
        row = saved_row(cfg)
        changed = changed_settings(cfg, row)
        if changed:
            raise ValueError(f"{cfg['run_name']} was saved with other settings {changed}. "
                             "Use retrain=True to replace it, or another run_name.")
        if verbose:
            print(f"{cfg['run_name']}: loaded the saved result")
        return {"row": row, "history": pd.read_csv(files["history"]),
                "confusion": pd.read_csv(files["confusion"], index_col=0),
                "per_class": pd.read_csv(files["per_class"], index_col=0)}
    forget(cfg)                    # a retrain, or a run interrupted before all files were written
    out = train(cfg, data=data, verbose=verbose)
    loader = make_loaders(out["data"], cfg["batch_size"], cfg["seed"])["val"]
    y_pred, y_true = predict(out["model"], loader, out["device"])
    files["confusion"].parent.mkdir(parents=True, exist_ok=True)
    confusion_table(y_true, y_pred, out["data"].classes).round(2).to_csv(files["confusion"], lineterminator="\n")
    per_class_report(y_true, y_pred, out["data"].classes).to_csv(files["per_class"], lineterminator="\n")
    loaded = run_or_load(cfg, verbose=False)          # same types as a loaded run
    return {**loaded, "data": out["data"], "model": out["model"]}


def forget(cfg: dict) -> None:
    """Remove a saved run (its row, history and tables) before training it again."""
    runs_file = resolve(cfg["results_dir"]) / f"runs_{cfg['cell_type']}.csv"
    if runs_file.exists():
        # plain text rows, so the other runs keep their values exactly as written
        with open(runs_file, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if r]
        name = rows[0].index("run_name")
        keep = [rows[0]] + [r for r in rows[1:] if r[name] != cfg["run_name"]]
        if len(keep) < len(rows):
            write_rows_safely(runs_file, keep)
    for path in _files(cfg).values():
        path.unlink(missing_ok=True)


def load_runs(results_dir, cell_type: str | None = None) -> pd.DataFrame:
    """All logged runs of one network, or of both (with cell_type None)."""
    cells = [cell_type] if cell_type else ["gru", "lstm"]
    files = [resolve(results_dir) / f"runs_{c}.csv" for c in cells]
    frames = [pd.read_csv(f) for f in files if f.exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
