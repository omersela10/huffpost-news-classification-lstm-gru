"""Articles -> tokenizer -> batches, for the pre-trained models.

The articles, the split and the 8 classes are Part A's (src.dataset.load_labelled), so every
score can be compared with the LSTM one to one: the same rows, the same class numbers (the
sorted class names, as in results/test/classes.json). The text is headline + description, as in
Part A, with no other cleaning: each model brings its own tokenizer.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import SPLITS
from src.dataset import load_labelled, quick_sample
from src.preprocess import build_text


@dataclass
class Articles:
    frame: pd.DataFrame          # row_id, split, category (the original one), label,
                                 # y (class number), text
    classes: list[str]           # class number -> name

    def part(self, split: str) -> pd.DataFrame:
        return self.frame[self.frame.split == split]


def load_articles(cfg: dict) -> Articles:
    """The labelled articles of every split (a small share of each in quick mode)."""
    df = load_labelled(cfg)
    if cfg["quick"]:
        df = quick_sample(df, cfg["quick_fraction"], cfg["seed"])
    classes = sorted(df.label.unique())
    index = {c: i for i, c in enumerate(classes)}
    df = df.assign(
        text=[build_text(h, d, cfg["use_description"])
              for h, d in zip(df.headline, df.short_description)],
        y=df.label.map(index).astype(np.int64))
    return Articles(df[["row_id", "split", "category", "label", "y", "text"]]
                    .reset_index(drop=True),
                    classes)


class EncodedArticles(Dataset):
    """Token ids of each article (not padded), its class number and row id."""

    def __init__(self, input_ids: list[list[int]], labels, row_ids):
        if not len(input_ids) == len(labels) == len(row_ids):
            raise ValueError("input_ids, labels and row_ids must have the same length")
        self.input_ids = input_ids
        self.labels = list(map(int, labels))
        self.row_ids = list(map(int, row_ids))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        return {"input_ids": self.input_ids[i], "label": self.labels[i],
                "row_id": self.row_ids[i]}


def encode(tokenizer, frame: pd.DataFrame, max_len: int) -> EncodedArticles:
    """Tokenize once, special tokens included, texts longer than max_len cut."""
    ids = tokenizer(frame.text.tolist(), truncation=True, max_length=max_len)["input_ids"]
    return EncodedArticles(ids, frame.y.tolist(), frame.row_id.tolist())


def make_collate(tokenizer):
    """Dynamic padding: each batch is padded only to its own longest article."""
    def collate(items: list[dict]) -> dict:
        batch = tokenizer.pad({"input_ids": [it["input_ids"] for it in items]},
                              return_tensors="pt")
        batch["labels"] = torch.tensor([it["label"] for it in items], dtype=torch.long)
        batch["row_ids"] = torch.tensor([it["row_id"] for it in items], dtype=torch.long)
        return batch
    return collate


def make_loader(dataset: EncodedArticles, tokenizer, batch_size: int, shuffle: bool,
                seed: int = 0) -> DataLoader:
    """num_workers=0: the same on Windows, Mac and Linux, and tokenizing is already done."""
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      collate_fn=make_collate(tokenizer), num_workers=0)


def token_lengths(tokenizer, texts: list[str], cuts=(64, 96, 128)) -> dict:
    """Length in tokens (special tokens included, not cut): mean, p95, p99, % that fit."""
    n = np.array([len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]])
    out = {"mean": round(float(n.mean()), 1), "p95": int(np.percentile(n, 95)),
           "p99": int(np.percentile(n, 99)), "max": int(n.max())}
    out.update({f"<= {c}": round(100 * float((n <= c).mean()), 1) for c in cuts})
    return out


def split_sizes(articles: Articles) -> pd.DataFrame:
    """Articles per split and class."""
    table = pd.crosstab(articles.frame.label, articles.frame.split)[list(SPLITS)]
    table.loc["all"] = table.sum()
    return table
