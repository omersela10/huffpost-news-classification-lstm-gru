"""part_b/src/models.py, train.py and runs.py on the tiny model (CPU, seconds)."""

import pandas as pd
import pytest
import torch

from part_b.src import runs as runs_mod
from part_b.src.config import load_config
from part_b.src.models import build_model, count_parameters, load_tokenizer, short_name, \
    tokenizer_dir
from part_b.src.runs import load_or_train, load_runs, run_name, train_and_save
from part_b.src.train import evaluate, final_eval, fit, param_groups, predictions_frame, \
    save_fp16


@pytest.mark.parametrize("name, short", [("bert-base-uncased", "bert"), ("roberta-base", "roberta"),
                                         ("bert-base-cased", "bert-base-cased"),
                                         ("roberta-large", "roberta-large"),
                                         ("microsoft/deberta-v3-base", "microsoft-deberta-v3-base"),
                                         ("C:\\models\\tiny-bert\\", "tiny-bert")])
def test_short_name(name, short):
    assert short_name(name) == short


def test_short_name_of_a_local_folder(tmp_path):
    folder = tmp_path / "student-6"
    folder.mkdir()
    assert short_name(str(folder)) == short_name(str(folder) + "/") == "student-6"


def test_run_names_name_only_what_changed():
    base = load_config()
    assert run_name(base) == "bert_s42"
    assert run_name({**base, "model": "roberta-base", "lr": 3e-5, "seed": 1}) == \
        "roberta_lr3e-05_s1"
    assert run_name({**base, "head_only": True}) == "bert_head_s42"
    assert run_name({**base, "quick": True}) == "bert_s42_quick"
    assert run_name({**base, "quick_epochs": 3}) == "bert_s42"     # ignored when not quick
    assert run_name({**base, "amp": False}) == "bert_ampFalse_s42"
    assert run_name({**base, "model": "bert-base-cased"}) == "bert-base-cased_s42"


def test_head_only_freezes_the_encoder(tiny_model_dir):
    full = build_model(str(tiny_model_dir), 3, 0.1)
    head = build_model(str(tiny_model_dir), 3, 0.1, head_only=True)
    t_full, total = count_parameters(full)
    t_head, total_head = count_parameters(head)
    assert t_full == total == total_head
    # BERT's head: its pooler (dense + tanh) and the output layer, as RoBERTa's head
    assert t_head == sum(p.numel() for p in head.classifier.parameters()) + \
        sum(p.numel() for p in head.bert.pooler.parameters())
    assert not any(p.requires_grad for p in head.bert.encoder.parameters())
    assert not any(p.requires_grad for p in head.bert.embeddings.parameters())


def test_no_weight_decay_on_bias_and_layernorm(tiny_model_dir):
    net = build_model(str(tiny_model_dir), 3, 0.1)
    decay, no_decay = param_groups(net, 0.01)
    names = {id(p): n for n, p in net.named_parameters()}
    assert all(p.ndim == 2 for p in decay["params"])
    assert any("LayerNorm" in names[id(p)] for p in no_decay["params"])
    assert no_decay["weight_decay"] == 0.0 and decay["weight_decay"] == 0.01


def test_tokenizer_local_copy_is_used(tiny_cfg, tiny_model_dir):
    # a hub name with a local copy is loaded from the copy (no internet needed)
    copy_dir = tokenizer_dir(tiny_cfg, "org/some-model")
    load_tokenizer(tiny_cfg, str(tiny_model_dir)).save_pretrained(copy_dir)
    tok = load_tokenizer(tiny_cfg, "org/some-model")
    assert tok("politics vote")["input_ids"][1:3] != [1, 1]          # not [UNK]
    assert copy_dir.name == "org__some-model"


def test_fit_learns_and_stops_early(tiny_cfg, tiny_articles, more_articles):
    out = fit({**tiny_cfg, "max_epochs": 8, "patience": 8, "lr": 5e-3}, more_articles,
              torch.device("cpu"), log=lambda m: None)
    h = out["history"]
    assert out["best_epoch"] == h.val_macro_f1.idxmax() + 1
    assert h.train_loss.iloc[-1] < h.train_loss.iloc[0]
    assert h.val_macro_f1.max() > 0.5                         # 3 classes, chance is 0.33
    stopped = fit({**tiny_cfg, "max_epochs": 6, "lr": 0.0}, tiny_articles, torch.device("cpu"),
                  log=lambda m: None)["history"]
    assert len(stopped) == 2                                  # no gain -> stop after patience 1
    # the returned model is the best epoch's (CPU, no mixed precision: exactly the same score)
    best = evaluate(final_eval(out["net"], out["val_loader"], torch.device("cpu")))
    assert best["macro_f1"] == pytest.approx(h.val_macro_f1.max(), abs=1e-9)


def test_evaluate_and_predictions_frame():
    out = {"logits": torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 0.0]]).numpy(),
           "labels": torch.tensor([0, 1, 1]).numpy(), "row_ids": torch.tensor([9, 3, 5]).numpy()}
    s = evaluate(out)
    assert s["accuracy"] == pytest.approx(2 / 3)
    frame = predictions_frame(out)
    assert frame.row_id.tolist() == [3, 5, 9]
    assert list(frame.columns) == ["row_id", "label", "pred", "logit_0", "logit_1"]


def test_train_and_save_writes_every_file(tiny_cfg, tiny_articles, monkeypatch):
    monkeypatch.setattr("part_b.src.data.load_articles", lambda cfg: tiny_articles)
    row = train_and_save(tiny_cfg, torch.device("cpu"), log=lambda m: None)
    name = run_name(tiny_cfg)
    res = runs_mod.results_dir(tiny_cfg)
    assert row["run_name"] == name and 0 <= row["fp16_flips"] <= 1
    assert (runs_mod.weights_path(tiny_cfg) / "config.json").is_file()
    assert (runs_mod.weights_path(tiny_cfg) / "tokenizer_config.json").is_file()
    assert len(pd.read_csv(res / "history" / f"{name}.csv")) == row["epochs_run"]
    pred = pd.read_csv(res / "predictions" / "val" / f"{name}.csv")
    assert len(pred) == len(tiny_articles.part("val"))
    runs = load_runs(tiny_cfg)
    assert runs.run_name.tolist() == [name] and runs.val_macro_f1.iloc[0] == row["val_macro_f1"]


def test_load_or_train_trains_once(tiny_cfg, monkeypatch):
    calls = []

    def fake_train(cfg, device, log=print):
        calls.append(cfg["seed"])
        row = {c: 0 for c in runs_mod.COLUMNS} | {k: cfg[k] for k in runs_mod.RUN_KEYS} | {
            "run_name": run_name(cfg)}
        runs_mod.save_row(cfg, row)
        return row

    monkeypatch.setattr(runs_mod, "train_and_save", fake_train)
    load_or_train(tiny_cfg, device="cpu")
    load_or_train(tiny_cfg, device="cpu")                    # loaded, not trained
    load_or_train(tiny_cfg, retrain=True, device="cpu")      # trained again, same single row
    load_or_train({**tiny_cfg, "seed": 1}, device="cpu")
    assert calls == [42, 42, 1]
    assert sorted(load_runs(tiny_cfg).run_name) == sorted([run_name(tiny_cfg),
                                                            run_name({**tiny_cfg, "seed": 1})])


def test_runs_csv_reads_back_what_was_saved(tiny_cfg):
    row = {c: 0 for c in runs_mod.COLUMNS} | {k: tiny_cfg[k] for k in runs_mod.RUN_KEYS} | {
        "run_name": run_name(tiny_cfg), "git_commit": "0123456", "device": "cpu",
        "timestamp": "2026-12-29T10:00:00", "val_macro_f1": 0.7693}
    runs_mod.save_row(tiny_cfg, row)
    loaded = load_or_train(tiny_cfg, device="cpu")
    assert loaded["git_commit"] == "0123456"                       # not the number 123456
    assert loaded["head_only"] is False and type(loaded["val_macro_f1"]) is float
    runs_mod.save_row(tiny_cfg, row | {"git_commit": ""})          # no git (the ZIP)
    assert load_or_train(tiny_cfg, device="cpu")["git_commit"] == ""


def test_a_saved_run_with_other_settings_is_an_error(tiny_cfg):
    row = {c: 0 for c in runs_mod.COLUMNS} | {k: tiny_cfg[k] for k in runs_mod.RUN_KEYS} | {
        "run_name": run_name(tiny_cfg), "lr": 0.5}
    runs_mod.save_row(tiny_cfg, row)
    with pytest.raises(ValueError, match="lr"):
        load_or_train(tiny_cfg, device="cpu")


def test_need_weights_stops_when_the_weights_are_missing(tiny_cfg):
    row = {c: 0 for c in runs_mod.COLUMNS} | {k: tiny_cfg[k] for k in runs_mod.RUN_KEYS} | {
        "run_name": run_name(tiny_cfg)}
    runs_mod.save_row(tiny_cfg, row)
    load_or_train(tiny_cfg, device="cpu")                          # the row is enough
    with pytest.raises(FileNotFoundError, match="weights"):
        load_or_train(tiny_cfg, device="cpu", need_weights=True)


def test_save_fp16_replaces_an_older_run(tiny_cfg, tiny_model_dir, tmp_path):
    net = build_model(str(tiny_model_dir), 3, 0.1)
    tok = load_tokenizer(tiny_cfg, str(tiny_model_dir))
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "old_file.bin").write_bytes(b"x" * 10)
    mb = save_fp16(net, tok, folder)
    assert not (folder / "old_file.bin").exists()
    assert not folder.with_name("run.tmp").exists()
    assert (folder / "model.safetensors").is_file() and mb > 0
