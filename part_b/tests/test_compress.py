"""part_b/src/compress.py: INT8, pruning, comparing outputs and the compressed versions of a
saved run (tiny random BERT, nothing is downloaded)."""

import pytest
import torch

transformers = pytest.importorskip("transformers", reason="Part B packages not installed")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from part_b.src import compress  # noqa: E402
from part_b.src.compress import quantize_int8, weights_size_mb  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = transformers.BertConfig(vocab_size=500, hidden_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, intermediate_size=128, num_labels=8)
    return transformers.BertForSequenceClassification(cfg).eval()


@pytest.fixture
def batch():
    ids = torch.randint(1, 500, (4, 12), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0                              # one shorter text, padded
    return {"input_ids": ids, "attention_mask": mask}


@torch.inference_mode()
def logits(model, batch):
    return model(**batch).logits


@pytest.mark.parametrize("embeddings", [True, False])
def test_int8_output_is_close_and_model_unchanged(model, batch, embeddings):
    before = logits(model, batch)
    int8 = quantize_int8(model, embeddings)
    assert torch.allclose(logits(int8, batch), before, atol=0.1)
    assert torch.equal(logits(model, batch), before)      # the original is not touched
    assert next(model.parameters()).dtype == torch.float32


def test_int8_is_smaller_and_embeddings_matter(model):
    full = weights_size_mb(model)
    linear_only = weights_size_mb(quantize_int8(model, embeddings=False))
    both = weights_size_mb(quantize_int8(model))
    assert both < linear_only < full


def test_int8_accepts_a_model_in_training_mode(model, batch):
    model.train()
    int8 = quantize_int8(model)
    assert not int8.training and model.training
    assert torch.equal(logits(int8, batch), logits(int8, batch))      # no dropout


def test_int8_save_and_load_gives_the_same_output(model, batch, tmp_path):
    int8 = quantize_int8(model)
    torch.save(int8.state_dict(), tmp_path / "int8.pt")
    again = quantize_int8(transformers.BertForSequenceClassification(model.config))
    again.load_state_dict(torch.load(tmp_path / "int8.pt", weights_only=True))
    assert torch.equal(logits(again, batch), logits(int8, batch))


def test_int8_works_with_and_without_token_types_and_on_a_sliced_batch(model, batch):
    int8 = quantize_int8(model)
    plain = logits(int8, batch)                           # BERT fills in token_type_ids itself
    with_types = {**batch, "token_type_ids": torch.zeros_like(batch["input_ids"])}
    assert torch.allclose(logits(int8, with_types), plain, atol=1e-5)
    sliced = {k: v[:, :6] for k, v in batch.items()}
    assert torch.allclose(logits(int8, sliced), logits(model, sliced), atol=0.1)


def test_int8_word_table_is_quantized_for_real(model):
    int8 = quantize_int8(model)
    assert int8.get_input_embeddings().weight().is_quantized
    assert int8.classifier.weight().dtype == torch.qint8


ENGINES = [e for e in ("x86", "fbgemm", "qnnpack") if e in torch.backends.quantized.supported_engines]


@pytest.mark.parametrize("engine", ENGINES)
def test_int8_runs_on_every_quantization_engine(model, batch, engine):
    # x86 / fbgemm: Intel and AMD CPUs (Windows, Linux, Intel Mac). qnnpack: ARM CPUs
    # (Apple Silicon Mac). The examiner's PC can be any of them.
    old = torch.backends.quantized.engine
    torch.backends.quantized.engine = engine
    try:
        int8 = quantize_int8(model)
        assert torch.allclose(logits(int8, batch), logits(model, batch), atol=0.1)
    finally:
        torch.backends.quantized.engine = old


# --- pruning ---

def test_pruning_zeroes_the_smallest_encoder_weights_globally(model):
    pruned = compress.prune_global(model, 0.5)
    weights = [m.weight for _, m in compress.encoder_linears(pruned)]
    zeros = sum(int((w == 0).sum()) for w in weights) / sum(w.numel() for w in weights)
    assert zeros == pytest.approx(0.5, abs=0.001)
    kept = torch.cat([w.abs().flatten() for w in weights if True])
    original = torch.cat([m.weight.abs().flatten() for _, m in compress.encoder_linears(model)])
    assert kept[kept > 0].min() >= original.kthvalue(int(0.5 * original.numel())).values
    table = compress.sparsity_table(pruned)
    assert len(table) == 12 and table.zeros.std() > 0         # global: layers differ
    # the embeddings, the head and the original model are not changed
    assert torch.equal(pruned.get_input_embeddings().weight, model.get_input_embeddings().weight)
    assert torch.equal(pruned.classifier.weight, model.classifier.weight)
    assert (compress.sparsity_table(model).zeros == 0).all()


def test_pruning_level_zero_and_bad_levels(model):
    assert (compress.sparsity_table(compress.prune_global(model, 0.0)).zeros == 0).all()
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError, match="pruning level"):
            compress.prune_global(model, bad)


def test_sparse_storage_saves_space_only_at_high_sparsity(model):
    dense = weights_size_mb(model)
    assert compress.sparse_size_mb(compress.prune_global(model, 0.1)) == pytest.approx(dense,
                                                                                     rel=0.02)
    assert compress.sparse_size_mb(compress.prune_global(model, 0.9)) < 0.9 * dense


# --- comparing a compressed model with its original ---

def output(logits, labels=(0, 1, 2, 0)):
    return {"logits": np.array(logits, dtype=np.float32), "labels": np.array(labels),
            "row_ids": np.arange(len(labels))}


def test_compare_counts_flips_both_ways_and_kl():
    ref = output([[5, 0, 0], [0, 5, 0], [5, 0, 0], [0, 5, 0]])    # right, right, wrong, wrong
    same = compress.compare(ref, ref)
    assert same == {"flips": 0.0, "right_to_wrong": 0.0, "wrong_to_right": 0.0, "kl": 0.0}
    new = output([[0, 5, 0], [0, 5, 0], [0, 0, 5], [5, 0, 0]])    # r->w, same, w->r, w->r
    c = compress.compare(ref, new)
    assert (c["flips"], c["right_to_wrong"], c["wrong_to_right"]) == (0.75, 0.25, 0.5)
    assert c["kl"] > 0
    shifted = {**new, "row_ids": new["row_ids"] + 1}
    with pytest.raises(ValueError, match="same articles"):
        compress.compare(ref, shifted)


def test_variant_names_devices_and_builds(model):
    assert compress.variant_name("roberta_s42", "int8") == "roberta_s42_int8"
    assert compress.variant_name("roberta_s42", "prune", 0.3) == "roberta_s42_prune0.3"
    assert compress.variant_device("int8", torch.device("cuda")).type == "cpu"
    assert compress.variant_device("fp16", torch.device("cuda")).type == "cuda"
    assert compress.build_variant(model, "fp32") is model
    assert next(compress.build_variant(model, "fp16").parameters()).dtype == torch.float16
    assert next(model.parameters()).dtype == torch.float32
    with pytest.raises(ValueError, match="unknown method"):
        compress.build_variant(model, "int4")


def test_best_prune_level():
    cfg = {"prune_max_drop": 0.01}
    rows = pd.DataFrame({"source": "t", "method": ["fp32", "prune", "prune", "prune"],
                         "level": [0.0, 0.1, 0.3, 0.5], "val_macro_f1": [0.79, 0.789, 0.781, 0.70]})
    assert compress.best_prune_level(cfg, rows, "t") == 0.3
    assert compress.best_prune_level({"prune_max_drop": 0.0}, rows, "t") == 0.0
    with pytest.raises(ValueError, match="FP32 reference"):
        compress.best_prune_level(cfg, rows, "other")


# --- the compressed versions of a saved run ---

def test_compressed_versions_of_a_saved_run(tiny_cfg, more_articles, monkeypatch):
    from part_b.src.runs import results_dir, run_name, train_and_save, weights_path

    monkeypatch.setattr("part_b.src.data.load_articles", lambda cfg: more_articles)
    cpu = torch.device("cpu")
    quiet = {"log": lambda m: None}
    run = {**tiny_cfg, "lr": 5e-3, "max_epochs": 2}
    trained = train_and_save(run, cpu, **quiet)
    source = run_name(run)
    rows = {}
    for method, level in (("fp32", 0.0), ("int8", 0.0), ("prune", 0.5)):
        item = {"cfg": run, "source": source, "method": method, "level": level,
                "variant": compress.variant_name(source, method, level)}
        rows[method] = compress.load_or_compress(item, device=cpu, **quiet)
    # FP32 again gives the run's own validation output
    assert rows["fp32"]["flips"] == 0 and rows["fp32"]["kl"] < 1e-6
    assert rows["fp32"]["val_macro_f1"] == trained["val_macro_f1"]
    assert rows["int8"]["device"] == "cpu" and rows["int8"]["size_mb"] < rows["fp32"]["size_mb"]
    assert rows["prune"]["nonzero_params"] < rows["prune"]["total_params"]
    res = results_dir(run)
    assert (res / "sparsity" / f"{source}_prune0.5.csv").is_file()
    assert (res / "predictions" / "val" / f"{source}_int8.csv").is_file()
    saved = compress.load_compression(run)
    assert list(saved.variant) == [f"{source}_fp32", f"{source}_int8", f"{source}_prune0.5"]
    assert compress.best_prune_level({**run, "prune_max_drop": 1.0}, saved, source) == 0.5
    # done versions are loaded, not built again: here the weights are gone
    import shutil
    shutil.rmtree(weights_path(run))
    item = {"cfg": run, "source": source, "method": "int8", "level": 0.0,
            "variant": f"{source}_int8"}
    assert compress.load_or_compress(item, device=cpu, **quiet)["size_mb"] == rows["int8"]["size_mb"]
    with pytest.raises(FileNotFoundError, match="weights"):
        compress.load_or_compress(item, retrain=True, device=cpu, **quiet)


def test_the_compression_tables(tiny_cfg, monkeypatch):
    from part_b.src import report
    from part_b.src.runs import results_dir

    monkeypatch.setattr(report, "teacher_run", lambda cfg, runs: {**tiny_cfg, "seed": 42})
    from part_b.src.runs import run_name
    t = run_name({**tiny_cfg, "seed": 42})
    rows = pd.DataFrame({
        "variant": [f"{t}_fp32", f"{t}_int8", f"{t}_prune0.5", "s_fp32"],
        "source": [t, t, t, "s"], "method": ["fp32", "int8", "prune", "fp32"],
        "level": [0.0, 0.0, 0.5, 0.0], "device": ["cuda", "cpu", "cuda", "cuda"],
        "val_macro_f1": [0.79, 0.785, 0.70, 0.78], "size_mb": [500.0, 125.0, 500.0, 330.0],
        "nonzero_params": [125_000_000, 125_000_000, 80_000_000, 82_000_000],
        "flips": [0.0, 0.02, 0.2, 0.0], "right_to_wrong": [0.0, 0.012, 0.15, 0.0],
        "wrong_to_right": [0.0, 0.008, 0.05, 0.0], "kl": [0.0, 0.01, 0.3, 0.0]})
    table = report.compression_table(tiny_cfg, None, rows)
    assert list(table.index) == [("teacher", "FP32"), ("teacher", "INT8"),
                                 ("teacher", "pruned 50%"), ("student", "FP32")]
    assert table.loc[("teacher", "INT8"), "change (points)"] == -0.5
    assert table.loc[("teacher", "INT8"), "times smaller"] == 4.0
    assert table.loc[("teacher", "pruned 50%"), "answers changed"] == "20.00%"

    folder = results_dir(tiny_cfg) / "predictions" / "val"
    folder.mkdir(parents=True)
    pd.DataFrame({"label": [0, 0, 1, 1], "pred": [0, 0, 1, 0]}).to_csv(folder / "v.csv")
    f1 = report.per_class_f1(tiny_cfg, ["v"], ["A", "B"])
    assert f1.loc["A", "v"] == pytest.approx(0.8) and f1.loc["B", "v"] == pytest.approx(2 / 3, abs=1e-4)
