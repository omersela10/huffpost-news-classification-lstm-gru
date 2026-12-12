"""Hyperparameter experiments for one network, in 4 steps.

1. one setting at a time from the base run (and the base run with 2 more seeds, to see how much
   the score moves by chance)
2. a small grid on the size of the network (layers x hidden size x dropout)
3. the training schedule (lowering the learning rate, waiting longer before stopping) on the
   best model of the grid
4. the best model with 2 more seeds

The GRU and the LSTM use the same base settings, the same values and the same seed, so their
results can be compared setting by setting. Runs are trained or loaded with run_or_load, so a
notebook shows the saved results on any PC in seconds.
"""

from itertools import product

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.config import load_config
from src.dataset import DATA_KEYS, prepare_data
from src.experiments import is_saved, run_or_load

# The base run: the pilot settings with the chosen embedding (GloVe 6B 300d).
BASE = dict(embedding="glove-6b-300d", lowercase=True, use_description=True,
            remove_stopwords=False, bidirectional=True, num_layers=1, hidden_size=128,
            dropout=0.3, pooling="last", batch_size=256, optimizer="adam", lr=0.001,
            freeze_embeddings=True, train_oov=True, max_len=64, min_freq=2,
            class_weights=False, max_epochs=30, patience=2, seed=42)

# The values to try for each setting. The base value is the base run itself.
PLAN = [("hidden_size", [64, 256, 512]), ("num_layers", [2, 3]), ("bidirectional", [False]),
        ("dropout", [0.0, 0.5]), ("lr", [0.01, 0.0003]), ("batch_size", [64, 512]),
        ("freeze_embeddings", [False]), ("max_len", [32, 128]), ("pooling", ["mean", "max"]),
        ("remove_stopwords", [True]), ("class_weights", [True]), ("use_description", [False])]

# Extra seeds of the base run: how much the score moves when only the seed changes.
SEEDS = [1, 2]

# A small version for any PC: 5% of the data, 2 epochs, GloVe 100d, 2 changed settings.
QUICK = dict(embedding="glove-6b-100d", quick=True, results_dir="results/quick",
             checkpoint_dir="checkpoints/quick")
QUICK_PLAN = [("hidden_size", [64]), ("pooling", ["mean"])]
QUICK_SEEDS = [1]

# Step 2: the settings that helped the GRU in step 1 (more layers, a bigger hidden size),
# combined, with more dropout as a possible need of a bigger network. The LSTM gets the same grid,
# so the two networks can be compared run by run.
GRID = dict(num_layers=[2, 3], hidden_size=[256, 512], dropout=[0.3, 0.5])
# Step 3: the training schedule. plateau = halve the learning rate when validation macro-F1 has
# not improved for 2 epochs in a row (lr_patience 1 = one epoch of grace). patience = epochs
# without gain before stopping. With patience 2 the run stops at the same moment the rate would
# be halved, so plateau alone changes nothing, it needs patience 4.
SCHEDULES = [dict(patience=4), dict(lr_scheduler="plateau"),
             dict(lr_scheduler="plateau", patience=4)]
# Step 4: the best model with more seeds.
FINAL_SEEDS = [1, 2]
QUICK_GRID = dict(num_layers=[2], hidden_size=[64], dropout=[0.3, 0.5])
QUICK_SCHEDULES = [dict(lr_scheduler="plateau", patience=4)]
QUICK_FINAL_SEEDS = [1]

# Short names of the settings in run names, in this order (other settings by their full name).
SHORT = {"num_layers": "l", "hidden_size": "h", "dropout": "d", "lr_scheduler": "",
         "patience": "p", "embedding": "", "embedding_dim": "dim", "seed": "seed"}


def run_name(net: str, param: str | None = None, value=None, quick: bool = False) -> str:
    """exp_<network>_<setting>_<value>. The base run is the saved pilot run of the same
    settings (pilot_<network>_glove300), so it is loaded, not trained again."""
    if param is None:
        return f"quick_{net}_base" if quick else f"pilot_{net}_glove300"
    return f"exp_{net}_{param}_{value}"


def sweep_configs(net: str, quick: bool = False) -> dict:
    """Configs of every run of one network, by run name, with the setting each one changes.

    Returns {run_name: (parameter, value, config)}. The base run has parameter "base" and the
    seed runs have parameter "seed"."""
    base = {**BASE, **(QUICK if quick else {}), "cell_type": net}
    plan, seeds = (QUICK_PLAN, QUICK_SEEDS) if quick else (PLAN, SEEDS)
    runs = {run_name(net, quick=quick): ("base", "", base)}
    for param, values in plan + [("seed", seeds)]:
        for value in values:
            if value == base[param]:
                raise ValueError(f"{param}={value} is the base value, it is already the base run")
            runs[run_name(net, param, value)] = (param, value, {**base, param: value})
    return {name: (param, value, load_config(overrides={**cfg, "run_name": name}))
            for name, (param, value, cfg) in runs.items()}


def _base(net: str, quick: bool) -> dict:
    return load_config(overrides={**BASE, **(QUICK if quick else {}), "cell_type": net})


def _changed(cfg: dict) -> list[str]:
    """The settings of a config that differ from the base run of its network and mode. Every
    setting counts (except the run name), so two different configs never get the same name."""
    base = _base(cfg["cell_type"], cfg["quick"])
    keys = list(SHORT) + sorted(k for k in base if k not in SHORT and k != "run_name")
    return [k for k in keys if cfg[k] != base[k]]


def describe(cfg: dict) -> str:
    """The settings that differ from the base run, for example "num_layers=3, hidden_size=256"."""
    return ", ".join(f"{k}={cfg[k]}" for k in _changed(cfg)) or "base"


def variant_name(cfg: dict) -> str:
    """exp_<network>_<what differs from the base run>, for example exp_gru_l3_h256_d0.5_plateau.
    The same settings always get the same name. Settings that step 1 already ran keep their
    step 1 name (for example the base run with another seed), so no run is trained twice."""
    same = lambda a, b: all(a[k] == b[k] for k in a if k != "run_name")
    for name, (_, _, known) in sweep_configs(cfg["cell_type"], cfg["quick"]).items():
        if same(cfg, known):
            return name
    return f"exp_{cfg['cell_type']}_" + "_".join(f"{SHORT.get(k, k)}{cfg[k]}" for k in _changed(cfg))


def variant_configs(start: dict, changes: list[dict], step: str) -> dict:
    """Runs that start from the settings of one run and change some of them.
    Returns {run_name: (step, description, config)}, like sweep_configs."""
    runs = {}
    for change in changes:
        cfg = load_config(overrides={k: v for k, v in {**start, **change}.items() if k != "run_name"})
        name = variant_name(cfg)
        runs[name] = (step, describe(cfg), {**cfg, "run_name": name})
    return runs


def grid_configs(net: str, quick: bool = False) -> dict:
    """Step 2: every combination of the GRID values, from the base run."""
    grid = QUICK_GRID if quick else GRID
    changes = [dict(zip(grid, values)) for values in product(*grid.values())]
    return variant_configs(_base(net, quick), changes, "grid")


def schedule_configs(start: dict) -> dict:
    """Step 3: the training schedules, from the best run so far."""
    return variant_configs(start, QUICK_SCHEDULES if start["quick"] else SCHEDULES, "schedule")


def final_seed_configs(start: dict) -> dict:
    """Step 4: the best run with more seeds."""
    seeds = QUICK_FINAL_SEEDS if start["quick"] else FINAL_SEEDS
    return variant_configs(start, [dict(seed=s) for s in seeds], "final seed")


def best_run(table: pd.DataFrame) -> str:
    """The run with the highest validation macro-F1 (the first one when two are equal)."""
    return table.loc[table["val macro-F1"].idxmax(), "run_name"]


def run_all(configs: dict, retrain: bool = False, verbose: bool = False) -> dict:
    """Train or load every run. Data is prepared once per text setting and shared.
    With retrain, every run is trained again except the base run: it is the pilot run of the
    pilot notebook, which owns it (retraining it here would replace the pilot's saved run)."""
    prepared, results = {}, {}
    for name, (step, _, cfg) in configs.items():
        again = retrain and not (step == "base" and not cfg["quick"])
        data = None
        if again or not is_saved(cfg):
            key = tuple(cfg[k] for k in DATA_KEYS)
            if key not in prepared:
                prepared[key] = prepare_data(cfg)
            data = prepared[key]
        out = run_or_load(cfg, data=data, retrain=again, verbose=verbose)
        results[name] = {k: v for k, v in out.items() if k not in ("model", "data")}
        del out                                     # frees the GPU for the next run
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def run_steps(net: str, quick: bool = False, retrain: bool = False) -> tuple[dict, dict]:
    """All 4 steps of one network, as its notebook runs them: step 1, the grid, the schedules on
    the best run of steps 1-2, the final seeds of the best run of steps 1-3 (seed runs are never
    chosen as the best). Returns (configs, results) of every run. A run that an earlier step
    already did keeps the step it was done in, final_seed_configs of the best run lists its
    final seeds."""
    configs = sweep_configs(net, quick)
    results = run_all(configs, retrain)

    def best_start() -> dict:
        table = sweep_table(configs, results)
        return configs[best_run(table[~table.parameter.isin(["seed", "final seed"])])][2]

    for make in (lambda: grid_configs(net, quick), lambda: schedule_configs(best_start()),
                 lambda: final_seed_configs(best_start())):
        step_configs = {n: c for n, c in make().items() if n not in configs}   # a reused run keeps its step
        results.update(run_all(step_configs, retrain))
        configs.update(step_configs)
    return configs, results


def sweep_table(configs: dict, results: dict) -> pd.DataFrame:
    """One row per run: the setting it changes, its validation scores and its cost."""
    rows = []
    for name, (param, value, cfg) in configs.items():
        row = results[name]["row"]
        rows.append({"network": cfg["cell_type"].upper(), "parameter": param, "value": str(value),
                     "run_name": name, "val macro-F1": float(row["val_macro_f1"]),
                     "val accuracy": float(row["val_accuracy"]),
                     "best epoch": int(row["best_epoch"]), "epochs": int(row["epochs_run"]),
                     "s / epoch": float(row["seconds_per_epoch"]),
                     "train min": round(float(row["train_seconds"]) / 60, 2),
                     "GPU memory MB": row["gpu_memory_mb"],
                     "trainable params": int(row["trainable_params"])})
    table = pd.DataFrame(rows)
    base = table[table.parameter == "base"].set_index("network")["val macro-F1"]
    table["vs base"] = (table["val macro-F1"] - table.network.map(base)).round(4)
    return table


def base_value(param: str, quick: bool = False):
    """The value of a setting in the base run, as shown in the tables."""
    return str({**BASE, **(QUICK if quick else {})}[param])


def plot_sweep(table: pd.DataFrame, noise: float | None = None, quick: bool = False,
               baseline: float | None = None):
    """Validation macro-F1 for each value of each setting, one panel per setting, one line per
    network. The base value is in every panel. The grey band is the base score +- noise."""
    params = [p for p in table.parameter.unique() if p not in ("base", "seed")]
    cols = 4
    rows = -(-len(params) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.8 * rows), squeeze=False)
    colors = {"GRU": "#2a6fb0", "LSTM": "#e07b39"}
    lo = table["val macro-F1"].min() - 0.01
    hi = table["val macro-F1"].max() + 0.01
    for ax, param in zip(axes.flat, params):
        for net, t in table.groupby("network"):
            base_row = t[t.parameter == "base"].assign(value=base_value(param, quick))
            part = pd.concat([base_row, t[t.parameter == param]])
            order = _value_order(part.value.tolist())
            part = part.set_index("value").loc[order]
            ax.plot(range(len(order)), part["val macro-F1"], "o-", color=colors.get(net),
                    label=net)
            base_f1 = base_row["val macro-F1"].iloc[0]
            if noise:
                ax.axhspan(base_f1 - noise, base_f1 + noise, color=colors.get(net), alpha=0.1)
            ax.set_xticks(range(len(order)), order, fontsize=8)
        if baseline is not None:
            ax.axhline(baseline, ls="--", c="gray", lw=1)
        ax.set_title(param, fontsize=10)
        ax.set_ylim(lo, hi)
        ax.tick_params(axis="y", labelsize=8)
    for ax in axes.flat[len(params):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Validation macro-F1 for each setting (others as in the base run)", y=1.0)
    fig.tight_layout()
    return fig


def _value_order(values: list[str]) -> list[str]:
    """Numbers in increasing order, everything else as given (base value first)."""
    try:
        return sorted(dict.fromkeys(values), key=float)
    except ValueError:
        return list(dict.fromkeys(values))
