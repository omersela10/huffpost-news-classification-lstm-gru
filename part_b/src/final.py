"""The final models on the test part, scored once, next to Part A's LSTM and GRU.

The models and their settings were chosen on validation only. Here each final model is scored
on the test part, and nothing is chosen from these scores. The final models:
    BERT and RoBERTa at their best learning rate, 3 seeds each
    the student that learns from the teacher, and the same student with no teacher, 3 seeds each
    the compressed versions of the teacher and of the student (first seed only)
Files:
    <results_dir>/predictions/test/<name>.csv   test predictions and logits of one model
The test scores and the bootstrap use Part A's code (src/final_test.py) on a table with one
column of predictions per model, as in results/test/predictions.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from part_b.src.runs import results_dir, run_name

PART_A = Path("results") / "test"                  # Part A's test predictions (read only)


def final_models(cfg: dict, runs: pd.DataFrame) -> list[dict]:
    """Every final model: name (its run or version name), group (the models whose seeds are
    averaged), cfg (its run), method and level (how it is compressed, fp32 = not at all)."""
    from part_b.src.compress import best_prune_level, load_compression, variant_name
    from part_b.src.models import short_name
    from part_b.src.report import DISPLAY_NAMES
    from part_b.src.sweep import best_distill, best_lr, control_run, teacher_run

    items = []
    for m in cfg["models"]:
        lr = best_lr(cfg, m, runs)
        for s in cfg["seeds"]:
            run = {**cfg, "model": m, "lr": lr, "head_only": False, "seed": s}
            items.append({"name": run_name(run), "group": DISPLAY_NAMES[short_name(m)],
                          "cfg": run, "method": "fp32", "level": 0.0})
    best = best_distill(cfg, runs)
    control = control_run(cfg, best["lr"], runs)
    for group, run in (("student with the teacher", best), ("student with no teacher", control)):
        for s in cfg["seeds"]:
            r = {**run, "seed": s}
            items.append({"name": run_name(r), "group": group, "cfg": r, "method": "fp32",
                          "level": 0.0})
    teacher = teacher_run(cfg, runs)
    level = best_prune_level(cfg, load_compression(cfg), run_name(teacher))
    for label, run, versions in (
            (DISPLAY_NAMES[short_name(teacher["model"])], teacher,
             [("fp16", 0.0), ("int8", 0.0), ("prune", level)]),
            ("student with the teacher", best, [("fp16", 0.0), ("int8", 0.0)])):
        for method, lvl in versions:
            if method == "prune" and lvl == 0:
                continue                             # no level kept the score
            version = f"pruned {lvl:.0%}" if method == "prune" else method.upper()
            items.append({"name": variant_name(run_name(run), method, lvl),
                          "group": f"{label}, {version}", "cfg": run, "method": method,
                          "level": float(lvl)})
    missing = [it["name"] for it in items if it["method"] == "fp32"
               and it["name"] not in set(runs.run_name)]
    if missing:
        raise ValueError(f"these final runs are not in runs.csv: {missing}")
    return items


def test_path(cfg: dict, name: str) -> Path:
    return results_dir(cfg) / "predictions" / "test" / f"{name}.csv"


def test_and_save(item: dict, device, log=print) -> pd.DataFrame:
    """Score one final model on the test part (built from its run's saved weights) and save
    its predictions. INT8 runs on the CPU, the others on `device`, with no mixed precision."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from part_b.src.compress import build_variant, variant_device
    from part_b.src.data import encode, load_articles, make_loader
    from part_b.src.runs import weights_path
    from part_b.src.train import free, predict, predictions_frame

    cfg = item["cfg"]
    folder = weights_path(cfg)
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"the weights of {run_name(cfg)} are not in {folder}. Train "
                                "the run first, or download its weights (README).")
    dev = variant_device(item["method"], device)
    log(f"testing {item['name']} on {dev}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    loader = make_loader(encode(tokenizer, load_articles(cfg).part("test"), cfg["max_len"]),
                         tokenizer, cfg["eval_batch_size"], False)
    net = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32)
    model = build_variant(net, item["method"], item["level"]).to(dev)
    frame = predictions_frame(predict(model, loader, dev, None))
    path = test_path(cfg, item["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    del model, net
    free(dev)
    return frame


def load_or_test(item: dict, retrain: bool = False, device=None, log=print) -> pd.DataFrame:
    """The model's test predictions: read when saved, else scored first."""
    from part_b.src.train import pick_device

    path = test_path(item["cfg"], item["name"])
    if path.is_file() and not retrain:
        return pd.read_csv(path, encoding="utf-8")
    return test_and_save(item, device or pick_device("auto"), log)


def part_a_runs(names_from: Path | None = None) -> pd.DataFrame:
    """Part A's best LSTM and GRU runs (the settings chosen on validation, 3 seeds each)."""
    from src.dataset import resolve

    scores = pd.read_csv(names_from or resolve(PART_A) / "test_scores.csv")
    return scores[scores.group == "best"][["network", "run_name", "seed"]].reset_index(drop=True)


def test_table(cfg: dict, items: list[dict], part_a: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """One column of test predictions per final model (by row_id, with the true label), and
    Part A's best LSTM and GRU runs joined on the same articles. Returns it and the classes."""
    from part_b.src.data import load_articles
    from src.dataset import resolve

    classes = load_articles(cfg).classes
    cols = []
    for it in items:
        f = pd.read_csv(test_path(cfg, it["name"]), encoding="utf-8")
        cols.append(f.set_index("row_id")[["label", "pred"]].rename(columns={"pred": it["name"]}))
    table = pd.concat([cols[0][["label"]]] + [c.drop(columns="label") for c in cols], axis=1)
    if any(not c.index.equals(cols[0].index) or (c.label != cols[0].label).any() for c in cols):
        raise ValueError("two models were scored on different articles or labels")
    if part_a:
        folder = resolve(PART_A)
        if json.loads((folder / "classes.json").read_text(encoding="utf-8")) != classes:
            raise ValueError("Part A numbers its classes differently")
        a = pd.read_csv(folder / "predictions.csv").set_index("row_id")
        if not table.index.isin(a.index).all() or (a.label.reindex(table.index) != table.label).any():
            raise ValueError("Part A's test predictions are not for the same articles")
        table = table.join(a[list(part_a_runs().run_name)])
    return table.reset_index(), classes


def groups(items: list[dict], part_a: bool = True) -> dict[str, list[str]]:
    """Group name -> its columns in the test table (the seeds of one model)."""
    out: dict[str, list[str]] = {}
    for it in items:
        out.setdefault(it["group"], []).append(it["name"])
    if part_a:
        for net, r in part_a_runs().groupby("network", sort=False):
            out[f"{net} (Part A)"] = list(r.run_name)
    return out


def scores_table(table: pd.DataFrame, group_cols: dict[str, list[str]], k: int,
                 n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Each group's test macro-F1 (mean over its seeds, with the spread of the seeds),
    accuracy, and the 95% bootstrap interval of the mean macro-F1 over test articles and
    seeds (src/final_test.py)."""
    from src.final_test import bootstrap, interval, test_scores

    boot = bootstrap(table, group_cols, k, n=n, seed=seed)
    rows = []
    for g, cols in group_cols.items():
        s = test_scores(table, cols, k)
        lo, hi = interval(boot[g])
        rows.append({"model": g, "seeds": len(cols),
                     "test macro-F1": round(s["test macro-F1"].mean(), 4),
                     "seed std": round(s["test macro-F1"].std(ddof=0), 4) if len(cols) > 1 else np.nan,
                     "95% interval": f"{lo:.4f} - {hi:.4f}",
                     "test accuracy": round(s["test accuracy"].mean(), 4)})
    return pd.DataFrame(rows).set_index("model")


def differences(table: pd.DataFrame, group_cols: dict[str, list[str]],
                pairs: list[tuple[str, str]], k: int, n: int = 1000,
                seed: int = 0) -> pd.DataFrame:
    """The difference in mean test macro-F1 of each pair (first minus second) on the same
    bootstrap resamples, with its 95% interval. A difference is called real only when the
    interval does not include 0."""
    from src.final_test import bootstrap, interval, test_scores

    used = {g: group_cols[g] for g in dict.fromkeys(x for p in pairs for x in p)}
    boot = bootstrap(table, used, k, n=n, seed=seed)
    rows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        lo, hi = interval(d)
        point = test_scores(table, used[a], k)["test macro-F1"].mean() \
            - test_scores(table, used[b], k)["test macro-F1"].mean()
        rows.append({"first": a, "second": b, "difference (points)": round(100 * point, 2),
                     "95% interval (points)": f"{100 * lo:.2f} to {100 * hi:.2f}",
                     "real": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def test_compare(cfg: dict, original: str, version: str) -> dict:
    """Answers changed and KL of a compressed version against its original on the test part
    (src/compress.compare). The answers are the saved predictions (the saved logits are
    rounded, so a near tie could flip), the KL comes from the logits."""
    from part_b.src.compress import compare

    def out(name):
        f = pd.read_csv(test_path(cfg, name), encoding="utf-8")
        logits = f[[c for c in f.columns if c.startswith("logit_")]].to_numpy(np.float32)
        return {"logits": logits, "labels": f.label.to_numpy(), "row_ids": f.row_id.to_numpy()}

    a, b = out(original), out(version)
    res = compare(a, b)
    pa, pb = (pd.read_csv(test_path(cfg, n), encoding="utf-8").pred.to_numpy()
              for n in (original, version))
    y = a["labels"]
    res.update(flips=float((pa != pb).mean()),
               right_to_wrong=float(((pa == y) & (pb != y)).mean()),
               wrong_to_right=float(((pa != y) & (pb == y)).mean()))
    return res
