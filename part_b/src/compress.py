"""Model compression after training: INT8 quantization, FP16 and magnitude pruning, and how a
compressed model's answers differ from its original's (distillation is in distill.py).

Each compressed version of a trained run is a "variant" with its own name, for example
roberta_s42_int8 or roberta_s42_prune0.3. Files of a variant:
    <results_dir>/compression.csv                    one row per variant
    <results_dir>/predictions/val/<variant>.csv      validation predictions and logits
    <results_dir>/sparsity/<variant>.csv             pruning: the share of zeros in each layer
A variant is built again from its run's saved weights when needed, so it has no weights files.
"""

import copy
import csv
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("fp32", "fp16", "int8", "prune")
COLUMNS = ["variant", "source", "method", "level", "device", "val_macro_f1", "val_accuracy",
           "val_loss", "size_mb", "sparse_size_mb", "total_params", "nonzero_params",
           "flips", "right_to_wrong", "wrong_to_right", "kl", "eval_seconds", "quick",
           "git_commit", "timestamp"]
TEXT_COLUMNS = ["variant", "source", "method", "device", "git_commit", "timestamp"]


def quantize_int8(model: nn.Module, embeddings: bool = True) -> nn.Module:
    """An INT8 copy of the model, for inference on the CPU only (the input is not changed).

    Post-training dynamic quantization (Lecture 8, slides 12-13): the weights of the linear
    layers are stored in INT8 with one scale per channel, and the activations are quantized
    at run time, so no calibration data is needed. With embeddings=True the word embedding
    table of a Hugging Face model is INT8 too. It is about a third of RoBERTa, and without it
    INT8 is no smaller than FP16. The position and token type tables are tiny and stay FP32.

    PyTorch marks torch.ao.quantization as deprecated. We use it because its replacement
    (torchao 0.18, INT8 weights and activations) ran about 40x slower than FP32 on our CPU.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
        from torch.ao.quantization import (float_qparams_weight_only_qconfig,
                                           per_channel_dynamic_qconfig, quantize_dynamic)
        layers = {nn.Linear: per_channel_dynamic_qconfig}
        if embeddings:
            words = model.get_input_embeddings()
            name = next(n for n, m in model.named_modules() if m is words)
            layers[name] = float_qparams_weight_only_qconfig
        int8 = quantize_dynamic(copy.deepcopy(model).cpu().float().eval(), layers)
    if embeddings:
        # The INT8 table cannot read a sliced batch such as ids[:, :20] (not contiguous).
        int8.get_input_embeddings().register_forward_pre_hook(
            lambda module, inputs: tuple(x.contiguous() for x in inputs))
    return int8


def weights_size_mb(model: nn.Module) -> float:
    """Size of the saved weights file in MB (1 MB = 10^6 bytes)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:   # Windows
        path = Path(folder) / "weights.pt"
        torch.save(model.state_dict(), path)
        return path.stat().st_size / 1e6


def encoder_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    """The linear layers of the encoder (attention and feed-forward). The embeddings and the
    classification head are not among them."""
    return [(n, m) for n, m in model.base_model.encoder.named_modules()
            if isinstance(m, nn.Linear)]


def prune_global(model: nn.Module, level: float) -> nn.Module:
    """A copy of the model with the smallest `level` share of the encoder's linear weights set
    to zero, ranked by absolute value over all those layers together (global magnitude
    pruning, Lecture 8, slide 23), with no retraining. Biases are kept. Weights equal to the
    threshold are all set to zero, so a little more than `level` can be zero when many weights
    share that value (at most a few hundredths of a percent for our models)."""
    if not 0 <= level < 1:
        raise ValueError(f"the pruning level must be in [0, 1), got {level}")
    pruned = copy.deepcopy(model)
    weights = [m.weight for _, m in encoder_linears(pruned)]
    k = int(level * sum(w.numel() for w in weights))
    if k:
        scores = torch.cat([w.detach().abs().flatten().float().cpu() for w in weights])
        threshold = scores.kthvalue(k).values
        with torch.no_grad():
            for w in weights:
                w.masked_fill_(w.abs() <= threshold.to(w.device, w.dtype), 0)
    return pruned


def sparsity_table(model: nn.Module) -> pd.DataFrame:
    """The share of zero weights in each linear layer of the encoder."""
    rows = [{"layer": n, "weights": m.weight.numel(),
             "zeros": float((m.weight == 0).float().mean())} for n, m in encoder_linears(model)]
    return pd.DataFrame(rows).set_index("layer").round(4)


def sparse_size_mb(model: nn.Module) -> float:
    """Size of the saved weights file in MB when every matrix with zeros is stored sparse if
    that is smaller: in CSR form, only the non-zero values with their column (int32) and the
    start of each row. Each non-zero then costs its value and an index, so sparse storage
    saves space only when more than half of a matrix is zero. (torch.save of a CSR tensor
    takes the full dense size, so its three parts are saved instead.)"""
    state = {}
    for k, v in model.state_dict().items():
        if v.dim() == 2 and v.is_floating_point() and (v == 0).any():
            s = v.to_sparse_csr()
            parts = {"values": s.values().clone(), "columns": s.col_indices().int(),
                     "rows": s.crow_indices().int()}
            sparse = sum(t.numel() * t.element_size() for t in parts.values())
            state[k] = parts if sparse < v.numel() * v.element_size() else v
        else:
            state[k] = v
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:   # Windows
        path = Path(folder) / "weights.pt"
        torch.save(state, path)
        return path.stat().st_size / 1e6


def compare(reference: dict, new: dict) -> dict:
    """How a compressed model's answers differ from its original's on the same articles
    (predict() output, same order): the share of changed predictions, split into right ->
    wrong and wrong -> right, and the mean KL divergence KL(original || compressed) of the
    class probabilities, in nats."""
    if not np.array_equal(reference["row_ids"], new["row_ids"]):
        raise ValueError("the two outputs are not for the same articles in the same order")
    y = reference["labels"]
    a, b = reference["logits"].argmax(1), new["logits"].argmax(1)
    log_p = F.log_softmax(torch.from_numpy(reference["logits"]).double(), 1)
    log_q = F.log_softmax(torch.from_numpy(new["logits"]).double(), 1)
    kl = (log_p.exp() * (log_p - log_q)).sum(1).mean()
    return {"flips": float((a != b).mean()),
            "right_to_wrong": float(((a == y) & (b != y)).mean()),
            "wrong_to_right": float(((a != y) & (b == y)).mean()),
            "kl": float(kl)}


def variant_name(source: str, method: str, level: float = 0.0) -> str:
    return f"{source}_prune{level:g}" if method == "prune" else f"{source}_{method}"


def compression_plan(cfg: dict, runs: pd.DataFrame | None = None) -> list[dict]:
    """The variants to build: the teacher in FP32 (the reference), FP16, INT8 and at each
    pruning level, and the best distilled student in FP32, FP16 and INT8."""
    from part_b.src.runs import run_name
    from part_b.src.sweep import best_distill, teacher_run

    teacher = teacher_run(cfg, runs)
    student = best_distill(cfg, runs)
    plan = []
    for run, methods in ((teacher, ["fp32", "fp16", "int8", "prune"]),
                         (student, ["fp32", "fp16", "int8"])):
        for m in methods:
            for level in (cfg["prune_levels"] if m == "prune" else [0.0]):
                plan.append({"cfg": run, "source": run_name(run), "method": m,
                             "level": float(level),
                             "variant": variant_name(run_name(run), m, level)})
    return plan


def variant_device(method: str, device: torch.device) -> torch.device:
    """INT8 runs on the CPU only (its kernels are CPU kernels). The others use `device`."""
    return torch.device("cpu") if method == "int8" else device


def build_variant(net: nn.Module, method: str, level: float = 0.0) -> nn.Module:
    """The compressed version of a trained FP32 model (the model itself is not changed)."""
    if method == "fp32":
        return net
    if method == "fp16":
        return copy.deepcopy(net).half()
    if method == "int8":
        return quantize_int8(net)
    if method == "prune":
        return prune_global(net, level)
    raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")


def load_compression(cfg: dict) -> pd.DataFrame:
    from part_b.src.runs import results_dir

    path = results_dir(cfg) / "compression.csv"
    if not path.is_file():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, encoding="utf-8", dtype={c: str for c in TEXT_COLUMNS},
                       keep_default_na=False)


def save_compression_row(cfg: dict, row: dict) -> None:
    """Add a variant's row to compression.csv, replacing an older row of the same variant."""
    from part_b.src.runs import results_dir

    path = results_dir(cfg) / "compression.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_compression(cfg)
    rows = rows[rows.variant != row["variant"]]
    rows = pd.concat([rows, pd.DataFrame([row])[COLUMNS]], ignore_index=True)
    rows.to_csv(path, index=False, encoding="utf-8", lineterminator="\n",
                quoting=csv.QUOTE_MINIMAL)


def reference_output(cfg: dict, source: str) -> dict:
    """The original run's saved validation output (FP32), in predict() form."""
    from part_b.src.runs import results_dir

    frame = pd.read_csv(results_dir(cfg) / "predictions" / "val" / f"{source}.csv",
                        encoding="utf-8")
    logits = frame[[c for c in frame.columns if c.startswith("logit_")]].to_numpy(np.float32)
    return {"logits": logits, "labels": frame.label.to_numpy(),
            "row_ids": frame.row_id.to_numpy()}


def compress_and_save(item: dict, device: torch.device, log=print) -> dict:
    """Build one variant from its run's saved weights, score it on the validation set and
    write its files. Returns its row."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from part_b.src.data import encode, load_articles, make_loader
    from part_b.src.models import count_parameters
    from part_b.src.runs import git_commit, results_dir, weights_path
    from part_b.src.train import evaluate, free, predict, predictions_frame

    cfg, name = item["cfg"], item["variant"]
    folder = weights_path(cfg)
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"the weights of {item['source']} are not in {folder}. Train "
                                "the run first, or download its weights (README).")
    dev = variant_device(item["method"], device)
    log(f"building {name} on {dev}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    loader = make_loader(encode(tokenizer, load_articles(cfg).part("val"), cfg["max_len"]),
                         tokenizer, cfg["eval_batch_size"], False)
    net = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32)
    model = build_variant(net, item["method"], item["level"]).to(dev)
    start = time.perf_counter()
    out = predict(model, loader, dev, None)
    seconds = time.perf_counter() - start

    ref = reference_output(cfg, item["source"])
    order = np.argsort(out["row_ids"])                # the saved output is sorted by row id
    out = {k: v[order] for k, v in out.items()}
    s = evaluate(out)
    total = count_parameters(net)[1]
    nonzero = sum(int((p != 0).sum()) for p in model.parameters()) \
        if item["method"] == "prune" else total
    res = results_dir(cfg)
    (res / "predictions" / "val").mkdir(parents=True, exist_ok=True)
    predictions_frame(out).to_csv(res / "predictions" / "val" / f"{name}.csv", index=False,
                                  lineterminator="\n")
    if item["method"] == "prune":
        (res / "sparsity").mkdir(parents=True, exist_ok=True)
        sparsity_table(model).to_csv(res / "sparsity" / f"{name}.csv", lineterminator="\n")
    row = {"variant": name, "source": item["source"], "method": item["method"],
           "level": item["level"], "device": str(dev),
           "val_macro_f1": round(s["macro_f1"], 4), "val_accuracy": round(s["accuracy"], 4),
           "val_loss": round(s["loss"], 4), "size_mb": round(weights_size_mb(model), 2),
           "sparse_size_mb": round(sparse_size_mb(model), 2) if item["method"] == "prune" else "",
           "total_params": total, "nonzero_params": nonzero,
           **{k: round(v, 5) for k, v in compare(ref, out).items()},
           "eval_seconds": round(seconds, 1), "quick": cfg["quick"],
           "git_commit": git_commit(), "timestamp": datetime.now().isoformat(timespec="seconds")}
    save_compression_row(cfg, row)
    del model, net
    free(dev)
    log(f"{name}: val macro-F1 {row['val_macro_f1']:.4f}, {row['size_mb']:.0f} MB, "
        f"{row['flips']:.2%} of the predictions changed")
    return row


def load_or_compress(item: dict, retrain: bool = False, device=None, log=print) -> dict:
    """The variant's row: loaded from compression.csv if it is there, else built first."""
    from part_b.src.train import pick_device

    rows = load_compression(item["cfg"])
    found = rows[rows.variant == item["variant"]]
    if len(found) and not retrain:
        return {k: (v.item() if hasattr(v, "item") else v)
                for k, v in found.iloc[0].to_dict().items()}
    return compress_and_save(item, device or pick_device("auto"), log)


def best_prune_level(cfg: dict, rows: pd.DataFrame, source: str) -> float:
    """The highest pruning level whose validation macro-F1 is at most `prune_max_drop` below
    the original's (0 if none is)."""
    r = rows[rows.source == source]
    base = r[r.method == "fp32"].val_macro_f1
    if base.empty:
        raise ValueError(f"the FP32 reference of {source} is not done yet")
    ok = r[(r.method == "prune") & (r.val_macro_f1 >= base.iloc[0] - cfg["prune_max_drop"])]
    return float(ok.level.astype(float).max()) if len(ok) else 0.0
