"""Fine-tuning a pre-trained model: one run, from the articles to saved weights and scores.

AdamW with weight decay (not on biases and LayerNorm), a linear schedule with warmup, mixed
precision on the GPU (BF16 when the GPU has it, else FP16), validation macro-F1 after every
epoch, early stopping, and the weights of the best epoch. A student run (a teacher is set)
learns from the teacher's outputs too (distill.py). The weights are saved in FP16 with
their tokenizer, and the check below counts the validation predictions that FP16 changes.
"""

import copy
import gc
import os
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from transformers import get_linear_schedule_with_warmup

from part_b.src.data import Articles, encode, make_loader
from part_b.src.distill import kd_loss, lookup, save_confidence, teacher_logits
from part_b.src.models import build_model, count_parameters, load_tokenizer
from src.evaluate import scores
from src.utils import set_seed


def pick_device(prefer: str = "auto") -> torch.device:
    if prefer == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda was asked for, but no CUDA GPU is available")
    use_gpu = prefer != "cpu" and torch.cuda.is_available()
    return torch.device("cuda" if use_gpu else "cpu")


def amp_dtype(device: torch.device, enabled: bool):
    """The mixed precision type, or None (CPU, or amp off)."""
    if not enabled or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def param_groups(net, weight_decay: float) -> list[dict]:
    """Weight decay on the weight matrices only, not on biases and LayerNorm (the usual
    setting for BERT-like models)."""
    decay, no_decay = [], []
    for name, p in net.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or "LayerNorm" in name or "layer_norm" in name
             else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


@torch.inference_mode()
def predict(net, loader, device, dtype=None) -> dict:
    """Logits (float32), true classes and row ids of every article in the loader."""
    net.eval()
    logits, labels, rows = [], [], []
    for batch in loader:
        inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out = net(**inputs).logits
        logits.append(out.float().cpu())
        labels.append(batch["labels"])
        rows.append(batch["row_ids"])
    return {"logits": torch.cat(logits).numpy(), "labels": torch.cat(labels).numpy(),
            "row_ids": torch.cat(rows).numpy()}


def evaluate(out: dict) -> dict:
    """macro-F1, accuracy and cross-entropy loss of predict() output."""
    pred = out["logits"].argmax(1)
    s = scores(out["labels"], pred)
    loss = F.cross_entropy(torch.from_numpy(out["logits"]), torch.from_numpy(out["labels"]))
    return {"macro_f1": float(s["macro_f1"]), "accuracy": float(s["accuracy"]),
            "loss": float(loss)}


def fit(cfg: dict, articles: Articles, device: torch.device, log=print) -> dict:
    """Train one run. Returns the best model (FP32), its tokenizer, the history, and the
    validation output of the best epoch."""
    set_seed(cfg["seed"])
    tokenizer = load_tokenizer(cfg, cfg["model"])
    train_set = encode(tokenizer, articles.part("train"), cfg["max_len"])
    val_set = encode(tokenizer, articles.part("val"), cfg["max_len"])
    train_loader = make_loader(train_set, tokenizer, cfg["batch_size"], True, cfg["seed"])
    val_loader = make_loader(val_set, tokenizer, cfg["eval_batch_size"], False)

    net = build_model(cfg["model"], len(articles.classes), cfg["dropout"],
                      cfg["head_only"], cfg["layers"]).to(device)
    teacher = None
    if cfg["teacher"]:
        sets = {"train": train_set, "val": val_set}
        logits = teacher_logits(cfg, sets, tokenizer, device, log)
        save_confidence(cfg, logits, sets)
        teacher = lookup(train_set.row_ids, logits["train"], device)
    elif cfg["kd_alpha"] < 1:
        raise ValueError("kd_alpha below 1 needs a teacher (the teacher setting is empty)")
    epochs = cfg["quick_epochs"] if cfg["quick"] else cfg["max_epochs"]
    optimizer = torch.optim.AdamW(param_groups(net, cfg["weight_decay"]), lr=cfg["lr"])
    total = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_ratio"] * total),
                                                total)
    dtype = amp_dtype(device, cfg["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    history, best, bad = [], None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        start, loss_sum, n = time.perf_counter(), 0.0, 0
        for batch in train_loader:
            inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = net(**inputs).logits.float()
            if teacher is None:
                loss = F.cross_entropy(logits, labels)
            else:
                loss = kd_loss(logits, teacher[batch["row_ids"].to(device)], labels,
                               cfg["kd_alpha"], cfg["kd_temperature"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"training loss is {loss.item()} in epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            n += len(labels)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        val = predict(net, val_loader, device, dtype)
        s = evaluate(val)
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "val_loss": s["loss"],
                        "val_macro_f1": s["macro_f1"], "val_accuracy": s["accuracy"],
                        "train_seconds": round(train_seconds, 1),
                        "val_seconds": round(time.perf_counter() - start - train_seconds, 1)})
        log(f"epoch {epoch}: train loss {loss_sum / n:.4f}, val macro-F1 {s['macro_f1']:.4f}, "
            f"{train_seconds:.0f} s")
        if best is None or s["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": s["macro_f1"], "epoch": epoch, "val": val,
                    "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best["state"])
    trainable, total_params = count_parameters(net)
    return {"net": net, "tokenizer": tokenizer, "history": pd.DataFrame(history),
            "best_epoch": best["epoch"], "val": best["val"], "val_loader": val_loader,
            "dtype": dtype, "trainable_params": trainable, "total_params": total_params}


def save_fp16(net, tokenizer, folder: Path) -> float:
    """Save the weights in FP16 with the tokenizer (the model itself stays FP32). Returns MB.

    Written to a new folder first, then put in place of the old one: no files of an older
    run are left, and on Windows a run that is open elsewhere gives a clear error."""
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    copy.deepcopy(net).cpu().half().save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    if folder.exists():
        gc.collect()                          # let go of models that were loaded from it
        try:
            shutil.rmtree(folder)
        except OSError as e:
            raise OSError(f"cannot replace {folder}: is a model loaded from it still open "
                          "(e.g. in a notebook)? Restart it and try again.") from e
    os.replace(tmp, folder)
    return sum(f.stat().st_size for f in folder.iterdir() if f.is_file()) / 1e6


def fp16_flips(folder: Path, val_loader, fp32_val: dict, device) -> float:
    """Share of validation predictions that change when the saved FP16 weights are used
    (both evaluated in FP32 with no mixed precision, so only the rounding differs)."""
    from transformers import AutoModelForSequenceClassification

    again = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32).to(device)
    out = predict(again, val_loader, device, None)
    del again
    return float((out["logits"].argmax(1) != fp32_val["logits"].argmax(1)).mean())


def predictions_frame(out: dict) -> pd.DataFrame:
    """row_id, label, pred and the logits (later: flips and KL against compressed models)."""
    frame = pd.DataFrame({"row_id": out["row_ids"], "label": out["labels"],
                          "pred": out["logits"].argmax(1)})
    for k in range(out["logits"].shape[1]):
        frame[f"logit_{k}"] = out["logits"][:, k].round(4)
    return frame.sort_values("row_id").reset_index(drop=True)


def final_eval(net, val_loader, device) -> dict:
    """Validation output of the best model in FP32, no mixed precision: the run's official
    validation scores and predictions, and the reference the FP16 weights are compared with."""
    return predict(net, val_loader, device, None)


def free(device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()

