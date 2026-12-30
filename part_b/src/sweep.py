"""The fine-tuning sweep: which runs to train, in which order.

    1. learning rates: every model with every learning rate in `lrs`, the first seed. When a
       model's best rate is the lowest (or highest) one tried, the next rate below it in
       `lrs_lower` (or above it in `lrs_higher`) is tried too, and so on while it improves.
    2. head only: every model with only its head trained (`head_only_lr`), the first seed
    3. seeds: every model with its best learning rate (validation macro-F1) and the other seeds

Then the distillation stages (KD_STAGES), with the better model as the teacher:
    4. student lr: the student with no teacher (the control) at each rate in `student_lrs`
    5. distillation: the student with the teacher, every temperature and alpha, at the best rate
    6. student seeds: the best distillation setting and the control with the other seeds

Every run goes through load_or_train, so a run that is already done is skipped, and a sweep
that stopped can simply be started again.
"""

import pandas as pd

from part_b.src.config import load_config
from part_b.src.runs import load_runs, run_name

STAGES = ("lr", "head", "seeds")
KD_STAGES = ("student_lr", "distill", "student_seeds")


def _lr_run(cfg: dict, model: str, lr: float) -> dict:
    return {**cfg, "model": model, "lr": lr, "head_only": False, "seed": cfg["seeds"][0]}


def model_lrs(cfg: dict, model: str, runs: pd.DataFrame | None = None) -> list[float]:
    """The learning rates to try for this model: `lrs`, then one step at a time beyond the
    edge while the edge is the best. Stops at the first step that is not better, or at a run
    that is not done yet (that run is the last one in the list)."""
    runs = load_runs(cfg) if runs is None else runs
    scores = dict(zip(runs.run_name, runs.val_macro_f1))
    lrs = sorted(cfg["lrs"])
    lower = sorted((x for x in cfg.get("lrs_lower", []) if x < lrs[0]), reverse=True)
    higher = sorted(x for x in cfg.get("lrs_higher", []) if x > lrs[-1])
    while True:
        f1 = [scores.get(run_name(_lr_run(cfg, model, lr))) for lr in lrs]
        if any(x is None for x in f1):
            return lrs
        best = lrs[max(range(len(lrs)), key=lambda i: (f1[i], -lrs[i]))]   # tie: lower lr
        if best == lrs[0] and lower:
            lrs.insert(0, lower.pop(0))
        elif best == lrs[-1] and higher:
            lrs.append(higher.pop(0))
        else:
            return lrs


def lr_runs(cfg: dict, runs: pd.DataFrame | None = None) -> list[dict]:
    """The learning-rate runs of every model, the extra steps beyond `lrs` included."""
    runs = load_runs(cfg) if runs is None else runs
    return [_lr_run(cfg, m, lr) for m in cfg["models"] for lr in model_lrs(cfg, m, runs)]


def head_runs(cfg: dict) -> list[dict]:
    return [{**cfg, "model": m, "lr": cfg["head_only_lr"], "head_only": True,
             "seed": cfg["seeds"][0]} for m in cfg["models"]]


def best_lr(cfg: dict, model: str, runs: pd.DataFrame | None = None) -> float:
    """The learning rate with the best validation macro-F1 for this model (first seed), the
    lower one in a tie. All learning-rate runs must be done first."""
    runs = load_runs(cfg) if runs is None else runs
    names = {run_name(c): c["lr"] for c in lr_runs(cfg, runs) if c["model"] == model}
    done = runs[runs.run_name.isin(list(names))]
    missing = sorted(set(names) - set(done.run_name))
    if missing:
        raise ValueError(f"the learning-rate runs are not all done yet: {missing}")
    done = done.assign(lr=done.run_name.map(names))
    # a tie goes to the lower learning rate (the safer choice), so the pick is always the same
    best = done.sort_values(["val_macro_f1", "lr"], ascending=[False, True]).iloc[0]
    return float(best.lr)


def seed_runs(cfg: dict, runs: pd.DataFrame | None = None) -> list[dict]:
    out = []
    for m in cfg["models"]:
        lr = best_lr(cfg, m, runs)
        out += [{**cfg, "model": m, "lr": lr, "head_only": False, "seed": s}
                for s in cfg["seeds"][1:]]
    return out


def teacher_run(cfg: dict, runs: pd.DataFrame | None = None) -> dict:
    """The teacher: the first seed of the model with the best mean validation macro-F1."""
    from part_b.src.report import choose_teacher            # report uses this module

    base = load_config()        # a fine-tuned model, whatever student settings cfg has
    cfg = {**cfg, **{k: base[k] for k in ("layers", "teacher", "kd_alpha", "kd_temperature")}}
    runs = load_runs(cfg) if runs is None else runs
    return choose_teacher(cfg, runs)["cfg"]


def control_run(cfg: dict, lr: float, runs: pd.DataFrame | None = None,
                seed: int | None = None) -> dict:
    """The student trained the normal way (no teacher): the teacher's model and settings
    with fewer layers."""
    t = teacher_run(cfg, runs)
    return {**t, "layers": cfg["student_layers"], "teacher": "", "kd_alpha": 1.0,
            "kd_temperature": load_config()["kd_temperature"], "lr": lr,
            "seed": cfg["seeds"][0] if seed is None else seed}


def _best(cfg: dict, plan: list[dict], runs: pd.DataFrame, what: str) -> dict:
    """The run of `plan` with the best validation macro-F1 (a tie goes to the earlier one)."""
    f1 = dict(zip(runs.run_name, runs.val_macro_f1))
    missing = [run_name(r) for r in plan if run_name(r) not in f1]
    if missing:
        raise ValueError(f"the {what} runs are not all done yet: {missing}")
    return max(plan, key=lambda r: (f1[run_name(r)], -plan.index(r)))


def student_lr_runs(cfg: dict, runs: pd.DataFrame | None = None) -> list[dict]:
    runs = load_runs(cfg) if runs is None else runs
    return [control_run(cfg, lr, runs) for lr in sorted(cfg["student_lrs"])]


def student_lr(cfg: dict, runs: pd.DataFrame | None = None) -> float:
    """The best rate for the student with no teacher (the lower one in a tie), used for every
    student so that the teacher is the only difference."""
    runs = load_runs(cfg) if runs is None else runs
    return float(_best(cfg, student_lr_runs(cfg, runs), runs, "student learning-rate")["lr"])


def distill_runs(cfg: dict, runs: pd.DataFrame | None = None) -> list[dict]:
    runs = load_runs(cfg) if runs is None else runs
    control = control_run(cfg, student_lr(cfg, runs), runs)
    teacher = run_name(teacher_run(cfg, runs))
    return [{**control, "teacher": teacher, "kd_alpha": a, "kd_temperature": t}
            for t in cfg["temperatures"] for a in cfg["alphas"]]


def best_distill(cfg: dict, runs: pd.DataFrame | None = None) -> dict:
    runs = load_runs(cfg) if runs is None else runs
    return _best(cfg, distill_runs(cfg, runs), runs, "distillation")


def student_seed_runs(cfg: dict, runs: pd.DataFrame | None = None) -> list[dict]:
    runs = load_runs(cfg) if runs is None else runs
    best = best_distill(cfg, runs)
    control = control_run(cfg, best["lr"], runs)
    return [{**r, "seed": s} for r in (best, control) for s in cfg["seeds"][1:]]


def stage_runs(cfg: dict, stage: str, runs: pd.DataFrame | None = None) -> list[dict]:
    """The runs of a stage, as far as the results so far tell (`runs`, or all saved runs): the
    learning-rate stage can grow after its runs are done, so a caller trains and asks again
    until nothing new comes."""
    if stage == "lr":
        return lr_runs(cfg, runs)
    if stage == "head":
        return head_runs(cfg)
    if stage == "seeds":
        return seed_runs(cfg, runs)
    if stage == "student_lr":
        return student_lr_runs(cfg, runs)
    if stage == "distill":
        return distill_runs(cfg, runs)
    if stage == "student_seeds":
        return student_seed_runs(cfg, runs)
    raise ValueError(f"unknown stage {stage!r}, expected one of {STAGES + KD_STAGES}")


def best_runs(cfg: dict, runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows of every seed of each model's best learning rate."""
    runs = load_runs(cfg) if runs is None else runs
    names = []
    for m in cfg["models"]:
        lr = best_lr(cfg, m, runs)
        names += [run_name({**cfg, "model": m, "lr": lr, "head_only": False, "seed": s})
                  for s in cfg["seeds"]]
    return runs[runs.run_name.isin(names)]
