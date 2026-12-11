"""Train one GRU / LSTM classifier from a config dict and log the run."""

import csv
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import DATA_KEYS, PreparedData, collate, prepare_data, resolve
from src.embeddings import build_embedding_matrix, load_vectors
from src.evaluate import scores
from src.models import RNNClassifier

RUN_COLUMNS = [
    "run_name", "timestamp", "cell_type", "embedding", "freeze_embeddings", "hidden_size",
    "num_layers", "bidirectional", "dropout", "pooling", "optimizer", "lr", "weight_decay",
    "train_oov", "batch_size", "max_epochs", "patience", "grad_clip", "lr_scheduler", "lr_factor",
    "lr_patience", "class_weights", "use_description", "lowercase", "remove_stopwords",
    "max_len", "min_freq", "embedding_dim", "quick", "quick_fraction", "quick_epochs",
    "seed", "vocab_size", "embedding_coverage",
    "trainable_params", "epochs_run", "best_epoch", "val_macro_f1", "val_accuracy",
    "test_macro_f1", "test_accuracy", "train_seconds", "seconds_per_epoch", "device",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Same results for the same seed where the GPU allows it. cuDNN RNN training can still
    # differ slightly between runs, so GPU results have a little run-to-run noise.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name: str = "auto") -> torch.device:
    """auto = an NVIDIA GPU when there is one, otherwise the CPU. Apple GPUs (mps)
    are used only when asked for, since recurrent layers are not fully supported there."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device cuda was asked for, but no CUDA GPU is available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device mps was asked for, but it is not available")
    return torch.device(name)


def make_loaders(data: PreparedData, batch_size: int, seed: int, num_workers: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=batch_size, collate_fn=collate, num_workers=num_workers,
              persistent_workers=num_workers > 0)
    return {"train": DataLoader(data.train, shuffle=True, generator=gen, **kw),
            "val": DataLoader(data.val, shuffle=False, **kw),
            "test": DataLoader(data.test, shuffle=False, **kw)}


def build_model(cfg: dict, data: PreparedData) -> tuple[RNNClassifier, float]:
    """The model with its embedding layer filled. Returns it and the embedding coverage.
    Random embeddings are always trained (freezing random vectors would not make sense).
    With freeze_embeddings and train_oov, only words without a pre-trained vector learn."""
    pretrained = None
    if cfg["embedding"] == "random":
        weights, coverage, dim = None, 0.0, cfg["embedding_dim"]
    else:
        vectors = load_vectors(cfg["embedding"], resolve(cfg["embeddings_dir"]), set(data.vocab.itos))
        if not vectors:
            raise ValueError(f"no word of the vocabulary was found in {cfg['embedding']}")
        dim = len(next(iter(vectors.values())))
        weights, coverage, pretrained = build_embedding_matrix(data.vocab.itos, vectors, dim, cfg["seed"])
    model = RNNClassifier(len(data.vocab), len(data.classes), cfg["cell_type"], dim,
                          cfg["hidden_size"], cfg["num_layers"], cfg["bidirectional"],
                          cfg["dropout"], cfg["pooling"], weights,
                          cfg["freeze_embeddings"] if weights is not None else False,
                          frozen_rows=pretrained if cfg["train_oov"] else None)
    return model, coverage


def class_weight_tensor(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Weights n / (k * count): rare classes count more in the loss."""
    counts = torch.bincount(labels, minlength=num_classes).float()
    return len(labels) / (num_classes * counts.clamp(min=1))


def _batch_weight(loss_fn, y) -> float:
    """What the batch counts in the epoch loss: its size, or its summed class weights
    (CrossEntropyLoss with weights is a weighted mean)."""
    return loss_fn.weight[y].sum().item() if loss_fn.weight is not None else len(y)


def train_epoch(model, loader, loss_fn, optimizer, device, grad_clip: float) -> tuple[float, dict]:
    model.train()
    total, n, preds, labels = 0.0, 0.0, [], []
    for ids, lengths, y in loader:
        ids, y = ids.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(ids, lengths)
        loss = loss_fn(logits, y)
        loss.backward()
        model.mask_frozen_grads()                    # before clipping: frozen rows have no say
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        w = _batch_weight(loss_fn, y)
        total += loss.item() * w
        n += w
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    return total / n, scores(torch.cat(labels).numpy(), torch.cat(preds).numpy())


@torch.no_grad()
def evaluate_epoch(model, loader, loss_fn, device) -> tuple[float, dict]:
    """Loss and scores on one part in a single pass."""
    model.eval()
    total, n, preds, labels = 0.0, 0.0, [], []
    for ids, lengths, y in loader:
        y = y.to(device)
        logits = model(ids.to(device), lengths)
        w = _batch_weight(loss_fn, y)
        total += loss_fn(logits, y).item() * w
        n += w
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    return total / n, scores(torch.cat(labels).numpy(), torch.cat(preds).numpy())


def append_run(row: dict, path: Path) -> None:
    """Add one row to runs_<cell>.csv. The header is written once and the columns are fixed."""
    check_runs_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RUN_COLUMNS})


def check_runs_file(path: Path) -> None:
    """Fail when an existing runs file has other columns (checked before training too)."""
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != RUN_COLUMNS:
            raise ValueError(f"{path} has different columns than RUN_COLUMNS. "
                             "Rename it or start a new results_dir.")


def check_data(cfg: dict, data: PreparedData) -> None:
    """Data passed to train() must have been built with the same settings."""
    keys = [k for k in DATA_KEYS if cfg["quick"] or k not in ("seed", "quick_fraction")]
    diff = [k for k in keys if data.settings.get(k) != cfg[k]]
    if diff:
        raise ValueError(f"the data was prepared with other settings: {diff}. "
                         "Call prepare_data(cfg) again.")


def train(cfg: dict, data: PreparedData | None = None, verbose: bool = True) -> dict:
    """Train with early stopping on validation macro-F1 and log the run.

    Returns model (best epoch), history (DataFrame), metrics, data, run row.
    The test part is scored only when cfg["evaluate_test"] is true.
    Checkpoints are saved on the CPU: load them with torch.load(path, map_location="cpu").
    """
    say = print if verbose else (lambda *a, **k: None)
    results_dir, checkpoint_dir = resolve(cfg["results_dir"]), resolve(cfg["checkpoint_dir"])
    runs_file = results_dir / f"runs_{cfg['cell_type']}.csv"
    check_runs_file(runs_file)                                 # fail now, not after training
    run_name = cfg["run_name"] or f"{cfg['cell_type']}_{datetime.now():%Y%m%d_%H%M%S}"
    if (results_dir / "history" / f"{run_name}.csv").exists():
        raise ValueError(f"run {run_name!r} already exists in {results_dir}. Use another run_name.")
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    if data is None:
        data = prepare_data(cfg)
    else:
        check_data(cfg, data)
    loaders = make_loaders(data, cfg["batch_size"], cfg["seed"], cfg["num_workers"])
    model, coverage = build_model(cfg, data)
    model.to(device)

    weights = class_weight_tensor(data.train.labels, len(data.classes)).to(device) \
        if cfg["class_weights"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    # No weight decay on the embeddings: it would also shrink the frozen pre-trained rows.
    emb = model.embedding.weight
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and p is not emb]}]
    if emb.requires_grad:
        groups.append({"params": [emb], "weight_decay": 0.0})
    opt_class = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = opt_class(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg["lr_factor"], patience=cfg["lr_patience"])
        if cfg["lr_scheduler"] == "plateau" else None)

    max_epochs = cfg["quick_epochs"] if cfg["quick"] else cfg["max_epochs"]
    say(f"{run_name}: {cfg['cell_type'].upper()} on {device}, train {len(data.train):,} / "
        f"val {len(data.val):,}, vocab {len(data.vocab):,}, embedding coverage {coverage:.1%}, "
        f"{model.count_parameters():,} trainable parameters")

    history, best_f1, best_epoch, best_state, waited = [], -1.0, 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_scores = train_epoch(model, loaders["train"], loss_fn, optimizer,
                                               device, cfg["grad_clip"])
        val_loss, val_scores = evaluate_epoch(model, loaders["val"], loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_macro_f1": train_scores["macro_f1"],
                        "val_macro_f1": val_scores["macro_f1"],
                        "val_accuracy": val_scores["accuracy"],
                        "lr": optimizer.param_groups[0]["lr"],
                        "seconds": time.perf_counter() - t0})
        say(f"  epoch {epoch:2d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
            f"val macro-F1 {val_scores['macro_f1']:.3f}  ({history[-1]['seconds']:.0f}s)")
        if scheduler:
            scheduler.step(val_scores["macro_f1"])
        if val_scores["macro_f1"] > best_f1:
            best_f1, best_epoch, waited = val_scores["macro_f1"], epoch, 0
            # a CPU copy: frees GPU memory, and the checkpoint loads on any PC
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg["patience"]:
                say(f"  early stop: no improvement for {cfg['patience']} epochs")
                break
    train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)

    metrics = {"val": evaluate_epoch(model, loaders["val"], loss_fn, device)[1]}
    if cfg["evaluate_test"]:
        metrics["test"] = evaluate_epoch(model, loaders["test"], loss_fn, device)[1]

    history = pd.DataFrame(history)
    (results_dir / "history").mkdir(parents=True, exist_ok=True)
    history.to_csv(results_dir / "history" / f"{run_name}.csv", index=False, lineterminator="\n")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "config": cfg, "vocab": data.vocab.itos, "classes": data.classes},
               checkpoint_dir / f"{run_name}.pt")

    row = {**{k: cfg[k] for k in RUN_COLUMNS if k in cfg}, "run_name": run_name,
           "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "vocab_size": len(data.vocab),
           "embedding_dim": model.embedding.embedding_dim,
           "freeze_embeddings": model.embedding_mode != "trained",
           "train_oov": model.embedding_mode == "frozen+oov",
           "embedding_coverage": round(coverage, 4), "trainable_params": model.count_parameters(),
           "epochs_run": len(history), "best_epoch": best_epoch,
           "val_macro_f1": round(metrics["val"]["macro_f1"], 4),
           "val_accuracy": round(metrics["val"]["accuracy"], 4),
           "test_macro_f1": round(metrics["test"]["macro_f1"], 4) if "test" in metrics else "",
           "test_accuracy": round(metrics["test"]["accuracy"], 4) if "test" in metrics else "",
           "train_seconds": round(train_seconds, 1),
           "seconds_per_epoch": round(train_seconds / len(history), 1), "device": device.type}
    append_run(row, runs_file)
    say(f"best epoch {best_epoch}: val macro-F1 {metrics['val']['macro_f1']:.3f}, "
        f"accuracy {metrics['val']['accuracy']:.3f} ({train_seconds:.0f}s)")
    return {"model": model, "history": history, "metrics": metrics, "data": data, "row": row,
            "device": device}
