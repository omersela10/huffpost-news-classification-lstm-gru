"""Knowledge distillation (Lecture 8): a small student learns from the outputs of the teacher.

The loss mixes the true label and the teacher's softened outputs (Hinton et al., 2015):

    L = alpha * CE(y, student) + (1 - alpha) * T^2 * KL(teacher_T || student_T)

where _T means softmax(logits / T). A higher temperature T softens both distributions, so
the student also sees how the teacher ranks the wrong classes. T^2 keeps the size of the
teacher part's gradients the same for every T. alpha = 1 is plain training (no teacher).

The teacher's logits on the training texts are computed once and kept in the weights folder,
so the teacher is not in GPU memory while the student trains.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from part_b.src.data import make_loader


def kd_loss(student: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor,
            alpha: float, temperature: float) -> torch.Tensor:
    """The distillation loss of a batch (logits of shape batch x classes)."""
    hard = F.cross_entropy(student, labels)
    if alpha >= 1:
        return hard
    t = temperature
    soft = F.kl_div(F.log_softmax(student / t, dim=1), F.softmax(teacher / t, dim=1),
                    reduction="batchmean") * t * t
    return alpha * hard + (1 - alpha) * soft


def entropy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Entropy (in bits) of softmax(logits / T) for every row: 0 = fully sure, 3 = all 8
    classes equal."""
    p = torch.softmax(torch.from_numpy(logits).float() / temperature, dim=1)
    return (-(p * torch.log2(p.clamp_min(1e-12))).sum(1)).numpy()


def confidence_table(logits: dict, labels: dict, temperatures) -> pd.DataFrame:
    """How sure the teacher is on each split: mean top probability and entropy at each
    temperature. A teacher that is surer on train than on val gives the student softer
    targets on new text than on the text it learns from."""
    rows = []
    for split, z in logits.items():
        row = {"split": split, "articles": len(z),
               "accuracy": float((z.argmax(1) == labels[split]).mean()),
               "mean top probability": float(torch.softmax(torch.from_numpy(z), 1)
                                             .max(1).values.mean())}
        for t in [1.0, *temperatures]:
            row[f"entropy T={t:g}"] = float(entropy(z, t).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("split").round(4)


def logits_file(cfg: dict, teacher: str) -> Path:
    from part_b.src.runs import weights_path
    return weights_path({**cfg, "teacher": ""}).parent / "teacher_logits" / f"{teacher}.npz"


def cache_key(cfg: dict) -> str:
    """What the saved teacher outputs depend on besides the texts: the teacher's training
    (its time in runs.csv, so a teacher trained again is not mixed up with the old one) and
    how the texts are turned into tokens."""
    from part_b.src.runs import load_runs

    runs = load_runs({**cfg, "teacher": ""})
    row = runs[runs.run_name == cfg["teacher"]] if not runs.empty else runs
    trained = str(row.timestamp.iloc[0]) if len(row) else ""
    return f"teacher trained {trained}, max_len {cfg['max_len']}, " \
           f"use_description {cfg['use_description']}"


def teacher_logits(cfg: dict, sets: dict, tokenizer, device, log=print) -> dict:
    """The teacher's logits for every set in `sets` (name -> encoded texts), computed once and
    kept in the weights folder. The teacher is loaded from its saved weights (FP16, used in
    FP32) and reads the same tokens as the student, so both see exactly the same text.
    The saved outputs are used only if the texts, the teacher's training and the tokens
    are the same (cache_key)."""
    from transformers import AutoModelForSequenceClassification

    from part_b.src.runs import weights_path
    from part_b.src.train import predict

    path = logits_file(cfg, cfg["teacher"])
    key = cache_key(cfg)
    if path.is_file():
        with np.load(path) as saved:     # closed before a new file replaces it (Windows)
            if ("key" in saved and str(saved["key"]) == key
                    and all(f"{k}_rows" in saved and
                            np.array_equal(saved[f"{k}_rows"], np.asarray(s.row_ids))
                            for k, s in sets.items())):
                return {k: saved[f"{k}_logits"] for k in sets}
    folder = weights_path({**cfg, "teacher": ""}).parent / cfg["teacher"]
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"the teacher's weights are not in {folder}. Train the teacher "
                                "first, or download its weights (README).")
    log(f"computing the outputs of the teacher {cfg['teacher']}")
    net = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32).to(device)
    out, arrays = {}, {"key": np.asarray(key)}
    for k, s in sets.items():
        loader = make_loader(s, tokenizer, cfg["eval_batch_size"], False)
        pred = predict(net, loader, device, None)           # the loader keeps the order
        if not np.array_equal(pred["row_ids"], np.asarray(s.row_ids)):
            raise RuntimeError("the teacher's outputs are not in the order of the texts")
        out[k] = pred["logits"].astype(np.float32)
        arrays[f"{k}_rows"] = np.asarray(s.row_ids)
        arrays[f"{k}_logits"] = out[k]
    del net
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return out


def save_confidence(cfg: dict, logits: dict, sets: dict) -> pd.DataFrame:
    """Write the teacher's confidence table to <results>/teacher/<teacher>.csv."""
    from part_b.src.runs import results_dir

    table = confidence_table(logits, {k: np.asarray(s.labels) for k, s in sets.items()},
                             cfg["temperatures"])
    path = results_dir(cfg) / "teacher" / f"{cfg['teacher']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, encoding="utf-8", lineterminator="\n")
    return table


def lookup(row_ids, logits: np.ndarray, device) -> torch.Tensor:
    """A table from row id to the teacher's logits, so a batch finds its rows by index."""
    rows = np.asarray(row_ids)
    table = torch.zeros(int(rows.max()) + 1, logits.shape[1])
    table[torch.from_numpy(rows)] = torch.from_numpy(logits)
    return table.to(device)
