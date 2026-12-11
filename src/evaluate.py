"""Metrics and plots for a trained classifier."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Predicted and true class indices for every example of the loader."""
    model.eval()
    preds, labels = [], []
    for ids, lengths, y in loader:
        preds.append(model(ids.to(device), lengths).argmax(1).cpu())
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def evaluate(model, loader, device) -> dict:
    """Accuracy and macro-F1 of the model on one loader."""
    y_pred, y_true = predict(model, loader, device)
    return scores(y_true, y_pred)


def scores(y_true, y_pred) -> dict:
    """Accuracy and macro-F1 (the main metric: every class counts the same)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}


def per_class_report(y_true, y_pred, classes: list[str]) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)),
                                                 average=None, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": n},
                        index=pd.Index(classes, name="class")).round(3)


def confusion_table(y_true, y_pred, classes: list[str]) -> pd.DataFrame:
    """Percent of each true class (rows) predicted as each class (columns)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)), normalize="true")
    return pd.DataFrame(100 * cm, index=classes, columns=classes)


def plot_confusion(table: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(table, annot=True, fmt=".0f", cmap="Blues", ax=ax,
                cbar_kws={"label": "% of true class"})
    ax.set(title=f"{title} (rows: true, columns: predicted)", xlabel="", ylabel="")
    fig.tight_layout()
    return fig


def plot_history(history: pd.DataFrame, title: str = ""):
    """Learning curves: loss and macro-F1 per epoch, train vs validation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in ((axes[0], "loss", "loss"), (axes[1], "macro_f1", "macro-F1")):
        ax.plot(history.epoch, history[f"train_{metric}"], "o-", label="train")
        ax.plot(history.epoch, history[f"val_{metric}"], "o-", label="validation")
        ax.set(xlabel="epoch", ylabel=label, title=f"{title} {label}".strip())
        ax.legend()
    fig.tight_layout()
    return fig
