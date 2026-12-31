"""Tables of the fine-tuning and distillation results, for the notebooks and the paper
(validation only)."""

import pandas as pd

from part_b.src.models import short_name
from part_b.src.runs import run_name
from part_b.src.sweep import best_distill, best_lr, best_runs, control_run, distill_runs, \
    head_runs, lr_runs, student_lr_runs, teacher_run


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


DISPLAY_NAMES = {"bert": "BERT", "roberta": "RoBERTa"}

# How each setting was chosen: searched on validation, or fixed with its reason.
HOW_CHOSEN = {
    "learning rate": "searched: best validation macro-F1",
    "layers trained": "compared: all layers against the head only",
    "batch size": "fixed: used in both papers",
    "max epochs": "fixed: the time budget, early stopping can end sooner",
    "early-stopping patience": "fixed: stop when validation macro-F1 does not improve",
    "warm-up": "fixed: as in the BERT fine-tuning code (RoBERTa paper: 6%)",
    "weight decay": "fixed: the value BERT and RoBERTa were pre-trained with",
    "dropout": "fixed: the value BERT and RoBERTa were pre-trained with",
    "max tokens": "measured on the data: nearly every text fits",
}


def compare_table(cfg: dict, runs: pd.DataFrame, vocab: dict | None = None) -> pd.DataFrame:
    """The two models side by side at their best learning rate: every setting with how it
    was chosen, then what it gave (first seed, and the mean over the seeds) and what it cost.
    `vocab` (model -> vocabulary size) adds the tokenizer row when given."""
    rows = runs.set_index("run_name")
    seeds = seeds_table(cfg, runs)
    cols = {}
    for m in cfg["models"]:
        lr = best_lr(cfg, m, runs)
        tried = sorted(c["lr"] for c in lr_runs(cfg, runs) if c["model"] == m)
        name = run_name({**cfg, "model": m, "lr": lr, "head_only": False,
                         "seed": cfg["seeds"][0]})
        if name not in rows.index:
            raise ValueError(f"the run {name} is not done yet")
        r = rows.loc[name]
        s = seeds.loc[short_name(m)]
        first, n = cfg["seeds"][0], int(s["seeds"])
        col = {"pre-trained model": m}
        if vocab:
            col["vocabulary size"] = f"{vocab[m]:,}"
        col |= {
            "learning rate": f"{lr:g} (tried {', '.join(f'{x:g}' for x in tried)})",
            "layers trained": "all" if not r.head_only else "head only",
            "batch size": int(r.batch_size),
            "max epochs": int(r.max_epochs),
            "early-stopping patience": int(r.patience),
            "warm-up": f"{r.warmup_ratio:.0%} of the steps",
            "weight decay": r.weight_decay,
            "dropout": r.dropout,
            "max tokens": int(r.max_len),
            "epochs run / best epoch": f"{int(r.epochs_run)} / {int(r.best_epoch)}",
            f"val macro-F1 (seed {first})": f"{r.val_macro_f1:.4f}",
            f"val macro-F1, mean ± std of {n} seeds":
                f"{s['val macro-F1 mean']:.4f} ± {s['val macro-F1 std']:.4f}",
            f"val accuracy, mean of {n} seeds": f"{s['val accuracy mean']:.4f}",
            "parameters": f"{int(r.total_params) / 1e6:.1f} M",
            "saved weights (FP16)": f"{r.weights_mb:.0f} MB",
            "minutes per epoch": f"{r.seconds_per_epoch / 60:.1f}",
        }
        cols[short_name(m)] = col
    t = pd.DataFrame(cols).rename(columns=DISPLAY_NAMES)
    t["how it was chosen"] = [HOW_CHOSEN.get(i, "") for i in t.index]
    return t.rename_axis("setting")


def _row(rows: pd.DataFrame, run: dict) -> pd.Series:
    name = run_name(run)
    if name not in rows.index:
        raise ValueError(f"the run {name} is not done yet")
    return rows.loc[name]


def student_lr_table(cfg: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """The student with no teacher at each learning rate tried (first seed)."""
    rows = runs.set_index("run_name")
    out = []
    for run in student_lr_runs(cfg, runs):
        r = _row(rows, run)
        out.append({"learning rate": f"{run['lr']:g}", "run": run_name(run),
                    "val macro-F1": round(r.val_macro_f1, 4),
                    "epochs run / best epoch": f"{int(r.epochs_run)} / {int(r.best_epoch)}"})
    return pd.DataFrame(out).set_index("learning rate")


def distill_table(cfg: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """Validation macro-F1 of the student that learns from the teacher, for every temperature
    (rows) and alpha (columns), first seed, best epoch in ()."""
    rows = runs.set_index("run_name")
    table = {}
    for run in distill_runs(cfg, runs):
        r = _row(rows, run)
        table.setdefault(f"alpha {run['kd_alpha']:g}", {})[f"T = {run['kd_temperature']:g}"] = \
            f"{r.val_macro_f1:.4f} ({int(r.best_epoch)})"
    return pd.DataFrame(table).rename_axis("temperature")


def distill_summary(cfg: dict, runs: pd.DataFrame) -> pd.DataFrame:
    """The teacher, the best student that learns from it and the same student with no teacher:
    mean and spread over the seeds, size and training time."""
    rows = runs.set_index("run_name")
    teacher = teacher_run(cfg, runs)
    best = best_distill(cfg, runs)
    control = control_run(cfg, best["lr"], runs)
    kinds = {"teacher": teacher,
             f"student with the teacher (T={best['kd_temperature']:g}, "
             f"alpha={best['kd_alpha']:g})": best,
             "student with no teacher": control}
    out = []
    for kind, run in kinds.items():
        r = pd.DataFrame([_row(rows, {**run, "seed": s}) for s in cfg["seeds"]])
        first = r.iloc[0]
        out.append({"model": kind,
                    "layers": int(first.layers) or 12,          # 0 = all the layers of a base model
                    "parameters (M)": round(first.total_params / 1e6, 1),
                    "learning rate": f"{run['lr']:g}",
                    "seeds": len(r),
                    "val macro-F1 mean": round(r.val_macro_f1.mean(), 4),
                    "val macro-F1 std": round(r.val_macro_f1.std(ddof=1), 4),
                    "val accuracy mean": round(r.val_accuracy.mean(), 4),
                    "min per epoch": round(r.seconds_per_epoch.mean() / 60, 1),
                    "saved weights (MB)": round(first.weights_mb)})
    return pd.DataFrame(out).set_index("model")


# --- compression ---

def _kind(cfg: dict, runs: pd.DataFrame, source: str) -> str:
    return "teacher" if source == run_name(teacher_run(cfg, runs)) else "student"


def compression_table(cfg: dict, runs: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Every compressed version against its FP32 original: quality, size and how many answers
    changed (validation set)."""
    out = []
    for _, r in rows.iterrows():
        base = rows[(rows.source == r.source) & (rows.method == "fp32")].iloc[0]
        level = f" {float(r.level):.0%}" if r.method == "prune" else ""
        out.append({"model": _kind(cfg, runs, r.source), "version": f"{r.method.upper()}{level}"
                    .replace("PRUNE", "pruned"),
                    "device": r.device,
                    "val macro-F1": round(float(r.val_macro_f1), 4),
                    "change (points)": round(100 * (float(r.val_macro_f1)
                                                    - float(base.val_macro_f1)), 2),
                    "size (MB)": round(float(r.size_mb)),
                    "times smaller": round(float(base.size_mb) / float(r.size_mb), 1),
                    "non-zero weights (M)": round(int(r.nonzero_params) / 1e6, 1),
                    "answers changed": f"{float(r.flips):.2%}",
                    "right to wrong": f"{float(r.right_to_wrong):.2%}",
                    "wrong to right": f"{float(r.wrong_to_right):.2%}",
                    "KL (nats)": round(float(r.kl), 4)})
    return pd.DataFrame(out).set_index(["model", "version"])


def per_class_f1(cfg: dict, variants: list[str], classes: list[str]) -> pd.DataFrame:
    """Validation F1 of every class for each version (from its saved predictions)."""
    from sklearn.metrics import f1_score

    from part_b.src.runs import results_dir

    table = {}
    for v in variants:
        p = pd.read_csv(results_dir(cfg) / "predictions" / "val" / f"{v}.csv", encoding="utf-8")
        table[v] = f1_score(p.label, p.pred, labels=range(len(classes)), average=None,
                            zero_division=0)
    return pd.DataFrame(table, index=pd.Index(classes, name="class")).round(4)
