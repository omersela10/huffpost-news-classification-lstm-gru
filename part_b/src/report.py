"""Tables of the fine-tuning results, for the notebook and the paper (validation only)."""

import pandas as pd

from part_b.src.models import short_name
from part_b.src.runs import run_name
from part_b.src.sweep import best_lr, best_runs, head_runs, lr_runs


def lr_table(cfg: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """Validation macro-F1 of every model and learning rate (first seed), best epoch in ()."""
    rows = runs.set_index("run_name")
    table = {}
    for run in lr_runs(cfg, runs):
        name = run_name(run)
        if name in rows.index:
            r = rows.loc[name]
            table.setdefault(short_name(run["model"]), {})[f"{run['lr']:g}"] = \
                f"{r.val_macro_f1:.4f} ({int(r.best_epoch)})"
    t = pd.DataFrame(table).T.rename_axis("model")
    return t[sorted(t.columns, key=float)].fillna("")     # lowest learning rate first


def seeds_table(cfg: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """Each model at its best learning rate: mean and spread (std) over the seeds."""
    best = best_runs(cfg, runs)
    out = []
    for m in cfg["models"]:
        lr = best_lr(cfg, m, runs)
        names = [run_name({**cfg, "model": m, "lr": lr, "head_only": False, "seed": s})
                 for s in cfg["seeds"]]
        r = best[best.run_name.isin(names)]
        out.append({"model": short_name(m), "lr": f"{lr:g}", "seeds": len(r),
                    "val macro-F1 mean": round(r.val_macro_f1.mean(), 4),
                    "val macro-F1 std": round(r.val_macro_f1.std(ddof=1), 4),
                    "val accuracy mean": round(r.val_accuracy.mean(), 4),
                    "min per epoch": round(r.seconds_per_epoch.mean() / 60, 1),
                    "epochs (mean)": round(r.epochs_run.mean(), 1)})
    return pd.DataFrame(out).set_index("model")


def head_table(cfg: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """Training only the head against training every layer (first seed, best lr)."""
    rows = runs.set_index("run_name")
    out = []
    for run in head_runs(cfg):
        m = run["model"]
        full = run_name({**cfg, "model": m, "lr": best_lr(cfg, m, runs), "head_only": False,
                         "seed": cfg["seeds"][0]})
        for kind, name in (("all layers", full), ("head only", run_name(run))):
            if name in rows.index:
                r = rows.loc[name]
                out.append({"model": short_name(m), "trained": kind,
                            "val macro-F1": round(r.val_macro_f1, 4),
                            "trainable parameters": f"{int(r.trainable_params):,}",
                            "share trained": f"{r.trainable_params / r.total_params:.1%}",
                            "min per epoch": round(r.seconds_per_epoch / 60, 1)})
    return pd.DataFrame(out).set_index(["model", "trained"])


def choose_teacher(cfg: dict, runs: pd.DataFrame) -> dict:
    """The better model: the higher mean validation macro-F1 over its seeds. The teacher run
    is its first seed (not the luckiest seed, which would favour it by chance)."""
    table = seeds_table(cfg, runs)
    short = table["val macro-F1 mean"].idxmax()
    model = next(m for m in cfg["models"] if short_name(m) == short)
    lr = best_lr(cfg, model, runs)
    teacher = {**cfg, "model": model, "lr": lr, "head_only": False, "seed": cfg["seeds"][0]}
    return {"model": model, "lr": lr, "run_name": run_name(teacher), "cfg": teacher,
            "margin": round(float(table["val macro-F1 mean"].max()
                                  - table["val macro-F1 mean"].min()), 4)}
