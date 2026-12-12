"""src/sweep.py: the one-setting-at-a-time plan, and running it on a small fake dataset."""

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from src import experiments, sweep
from src.experiments import changed_settings, is_saved, saved_row
from tests.test_training import project  # noqa: F401  (the small dataset fixture)

COMPARED = [k for k in experiments.RUN_COLUMNS if k not in experiments.NOT_SETTINGS]


@pytest.mark.parametrize("net", ["gru", "lstm"])
def test_every_run_changes_one_setting(net):
    configs = sweep.sweep_configs(net)
    base = configs[sweep.run_name(net)][2]
    assert base["run_name"] == f"pilot_{net}_glove300"
    for name, (param, value, cfg) in configs.items():
        diff = [k for k in cfg if k != "run_name" and cfg[k] != base[k]]
        assert diff == ([] if param == "base" else [param]), name
        if param != "base":
            assert cfg[param] == value and name == f"exp_{net}_{param}_{value}"
    n_values = sum(len(v) for _, v in sweep.PLAN)
    assert len(configs) == 1 + n_values + len(sweep.SEEDS)


def test_both_networks_get_the_same_plan():
    gru, lstm = sweep.sweep_configs("gru"), sweep.sweep_configs("lstm")
    assert [(p, v) for p, v, _ in gru.values()] == [(p, v) for p, v, _ in lstm.values()]
    for (_, _, a), (_, _, b) in zip(gru.values(), lstm.values()):
        assert {k: a[k] for k in COMPARED if k not in ("cell_type", "run_name")} == \
               {k: b[k] for k in COMPARED if k not in ("cell_type", "run_name")}


def test_base_value_cannot_be_planned(monkeypatch):
    monkeypatch.setattr(sweep, "PLAN", [("hidden_size", [128])])
    with pytest.raises(ValueError, match="base value"):
        sweep.sweep_configs("gru")


@pytest.mark.parametrize("net", ["gru", "lstm"])
def test_base_run_is_the_saved_pilot_run(net):
    cfg = sweep.sweep_configs(net)[sweep.run_name(net)][2]
    assert is_saved(cfg)
    assert changed_settings(cfg, saved_row(cfg)) == []


def test_quick_plan_is_small():
    configs = sweep.sweep_configs("gru", quick=True)
    assert len(configs) == 4
    for _, _, cfg in configs.values():
        assert cfg["quick"] and cfg["results_dir"] == "results/quick"
        assert cfg["embedding"] == "glove-6b-100d"


def test_sweep_runs_loads_and_plots(project, monkeypatch):  # noqa: F811
    settings = {k: v for k, v in project.items() if k not in ("run_name", "cell_type")}
    monkeypatch.setattr(sweep, "BASE", {**settings, "max_epochs": 2})
    monkeypatch.setattr(sweep, "PLAN", [("hidden_size", [8]), ("pooling", ["mean"])])
    monkeypatch.setattr(sweep, "SEEDS", [1])
    configs = sweep.sweep_configs("gru")
    results = sweep.run_all(configs)
    assert all("model" not in r for r in results.values())
    table = sweep.sweep_table(configs, results)
    assert table.parameter.tolist() == ["base", "hidden_size", "pooling", "seed"]
    assert table.loc[table.parameter == "base", "vs base"].item() == 0
    assert table["vs base"].round(4).tolist() == \
        (table["val macro-F1"] - table["val macro-F1"].iloc[0]).round(4).tolist()

    monkeypatch.setattr(experiments, "train", lambda *a, **k: pytest.fail("trained again"))
    again = sweep.sweep_table(configs, sweep.run_all(configs))
    assert again.equals(table)

    fig = sweep.plot_sweep(table, noise=0.01, baseline=0.5)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["hidden_size", "pooling"]
    pooling_ax = fig.axes[1]
    assert [t.get_text() for t in pooling_ax.get_xticklabels()] == ["last", "mean"]


def test_value_order():
    assert sweep._value_order(["128", "64", "512"]) == ["64", "128", "512"]
    assert sweep._value_order(["0.001", "0.01", "0.0003"]) == ["0.0003", "0.001", "0.01"]
    assert sweep._value_order(["last", "mean", "max"]) == ["last", "mean", "max"]
    assert sweep._value_order(["True", "False", "True"]) == ["True", "False"]


def test_grid_runs_are_every_combination():
    grid = sweep.grid_configs("gru")
    assert len(grid) == 8
    combos = {(c["num_layers"], c["hidden_size"], c["dropout"]) for _, _, c in grid.values()}
    assert combos == {(l, h, d) for l in (2, 3) for h in (256, 512) for d in (0.3, 0.5)}
    assert "exp_gru_l3_h256" in grid and "exp_gru_l3_h256_d0.5" in grid
    for _, desc, cfg in grid.values():
        assert desc.startswith(f"num_layers={cfg['num_layers']}, hidden_size={cfg['hidden_size']}")


def test_schedules_and_seeds_start_from_the_given_run():
    start = sweep.grid_configs("lstm")["exp_lstm_l2_h512_d0.5"][2]
    sched = sweep.schedule_configs(start)
    assert list(sched) == ["exp_lstm_l2_h512_d0.5_p4", "exp_lstm_l2_h512_d0.5_plateau",
                           "exp_lstm_l2_h512_d0.5_plateau_p4"]
    for step, _, cfg in sched.values():
        assert step == "schedule"
        assert (cfg["num_layers"], cfg["hidden_size"], cfg["dropout"]) == (2, 512, 0.5)
    final = sweep.final_seed_configs(sched["exp_lstm_l2_h512_d0.5_plateau_p4"][2])
    assert [c["seed"] for _, _, c in final.values()] == [1, 2]
    assert all(c["lr_scheduler"] == "plateau" and c["patience"] == 4 for _, _, c in final.values())
    assert list(final)[0] == "exp_lstm_l2_h512_d0.5_plateau_p4_seed1"


def test_names_do_not_clash_between_steps():
    for net in ("gru", "lstm"):
        names = list(sweep.sweep_configs(net)) + list(sweep.grid_configs(net))
        for _, _, cfg in sweep.grid_configs(net).values():
            names += list(sweep.schedule_configs(cfg)) + list(sweep.final_seed_configs(cfg))
        assert len(names) == len(set(names))


def test_best_run():
    t = pd.DataFrame({"run_name": ["a", "b", "c"], "val macro-F1": [0.7, 0.75, 0.75]})
    assert sweep.best_run(t) == "b"


@pytest.mark.parametrize("quick", [False, True])
def test_base_as_best_run_reuses_the_seed_runs(quick):
    """When the base run is the best, step 4 needs the base run with other seeds: those are the
    seed runs of step 1, so they keep their names and are not trained twice."""
    configs = sweep.sweep_configs("gru", quick=quick)
    base = configs[sweep.run_name("gru", quick=quick)][2]
    final = sweep.final_seed_configs(base)
    step1_seeds = [n for n, (p, _, _) in configs.items() if p == "seed"]
    assert list(final) == step1_seeds
    for name, (_, _, cfg) in final.items():
        assert cfg == configs[name][2]


def test_every_changed_setting_is_in_the_name():
    start = sweep.grid_configs("gru")["exp_gru_l2_h512_d0.5"][2]
    runs = sweep.variant_configs(start, [dict(lr_factor=0.3), dict(weight_decay=0.01)], "test")
    assert list(runs) == ["exp_gru_l2_h512_d0.5_lr_factor0.3", "exp_gru_l2_h512_d0.5_weight_decay0.01"]


def test_quick_names_need_no_quick_argument():
    for _, _, cfg in sweep.grid_configs("gru", quick=True).values():
        assert "embedding" not in sweep.variant_name(cfg)
        assert sweep.describe(cfg).startswith("num_layers=2, hidden_size=64")


def test_retrain_keeps_the_pilot_base_run(monkeypatch):
    configs = sweep.sweep_configs("gru")
    base_name = sweep.run_name("gru")
    some = {base_name: configs[base_name], "exp_gru_lr_0.01": configs["exp_gru_lr_0.01"]}
    calls = {}

    def fake_run_or_load(cfg, data=None, retrain=False, verbose=False):
        calls[cfg["run_name"]] = retrain
        return {}

    monkeypatch.setattr(sweep, "is_saved", lambda cfg: True)
    monkeypatch.setattr(sweep, "run_or_load", fake_run_or_load)
    monkeypatch.setattr(sweep, "prepare_data", lambda cfg: None)
    sweep.run_all(some, retrain=True)
    assert calls == {base_name: False, "exp_gru_lr_0.01": True}


def test_run_steps_runs_all_4_steps_once(project, monkeypatch):  # noqa: F811
    settings = {k: v for k, v in project.items() if k not in ("run_name", "cell_type")}
    monkeypatch.setattr(sweep, "BASE", {**settings, "max_epochs": 2})
    monkeypatch.setattr(sweep, "PLAN", [("hidden_size", [8])])
    monkeypatch.setattr(sweep, "SEEDS", [1])
    monkeypatch.setattr(sweep, "GRID", dict(num_layers=[2], hidden_size=[8], dropout=[0.3]))
    monkeypatch.setattr(sweep, "SCHEDULES", [dict(patience=3)])
    monkeypatch.setattr(sweep, "FINAL_SEEDS", [1])
    configs, results = sweep.run_steps("lstm")
    table = sweep.sweep_table(configs, results)
    assert set(table.parameter) >= {"base", "hidden_size", "grid", "schedule"}
    start = sweep.best_run(table[~table.parameter.isin(["seed", "final seed"])])
    assert set(sweep.final_seed_configs(configs[start][2])) <= set(results)
    assert (table.parameter == "seed").sum() == 1            # step 1's seed run keeps its step
    assert set(configs) == set(results)

    trained = []
    monkeypatch.setattr(experiments, "train", lambda *a, **k: trained.append(1))
    again, _ = sweep.run_steps("lstm")
    assert list(again) == list(configs) and not trained


def test_run_steps_base_run_best_reuses_its_seed_runs(project, monkeypatch):  # noqa: F811
    # when the base run stays the best, its final seeds are the seed runs of step 1
    settings = {k: v for k, v in project.items() if k not in ("run_name", "cell_type")}
    monkeypatch.setattr(sweep, "BASE", {**settings, "max_epochs": 2})
    monkeypatch.setattr(sweep, "PLAN", [("hidden_size", [8])])
    monkeypatch.setattr(sweep, "SEEDS", [1])
    monkeypatch.setattr(sweep, "GRID", dict(num_layers=[2], hidden_size=[8], dropout=[0.3]))
    monkeypatch.setattr(sweep, "SCHEDULES", [dict(patience=3)])
    monkeypatch.setattr(sweep, "FINAL_SEEDS", [1])
    base = sweep.run_name("lstm")
    monkeypatch.setattr(sweep, "best_run", lambda table: base)
    configs, results = sweep.run_steps("lstm")
    table = sweep.sweep_table(configs, results)
    final = sweep.final_seed_configs(configs[base][2])
    assert set(final) <= set(results) and set(configs) == set(results)
    assert (table.parameter == "final seed").sum() == 0      # nothing trained twice
    assert set(table.loc[table.run_name.isin(final), "parameter"]) == {"seed"}
