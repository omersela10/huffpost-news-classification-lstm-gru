"""From the raw JSON to PyTorch datasets: clean, split, merge labels, tokenize, encode."""

import hashlib
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src import data
from src.preprocess import build_text, preprocess
from src.vocab import PAD_ID, Vocab

ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    """Relative paths in the config are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class NewsDataset(Dataset):
    """Encoded texts (token ids) and class indices."""

    def __init__(self, ids: list[list[int]], labels: list[int]):
        if len(ids) != len(labels):
            raise ValueError("ids and labels must have the same length")
        self.ids = [torch.tensor(x, dtype=torch.long) for x in ids]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def collate(batch):
    """Pad a batch to its longest text. Returns ids (B, T), lengths (B,), labels (B,)."""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    return pad_sequence(seqs, batch_first=True, padding_value=PAD_ID), lengths, torch.stack(labels)


def _cache_path(cfg: dict) -> Path:
    """One cache file per data file and text settings. The preprocessing code and the
    NLTK version are part of the key, so changing either one makes a new cache."""
    import nltk

    data_file = resolve(cfg["data_path"])
    stat = data_file.stat()
    code = (ROOT / "src" / "preprocess.py").read_bytes()
    key = repr((data_file.name, stat.st_size, stat.st_mtime_ns, cfg["use_description"],
                cfg["lowercase"], cfg["remove_stopwords"], nltk.__version__,
                hashlib.sha1(code).hexdigest()))
    return resolve(cfg["cache_dir"]) / f"tokens_{hashlib.sha1(key.encode()).hexdigest()[:12]}.pkl"


def tokenize_rows(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Tokens per row (index = df.index). Cached on disk, since the full dataset takes ~1-2 min."""
    path = _cache_path(cfg)
    cache = _read_cache(path)
    missing = df[~df.row_id.isin(cache.keys())]
    for row_id, h, d in zip(missing.row_id, missing.headline, missing.short_description):
        text = build_text(h, d, cfg["use_description"])
        cache[int(row_id)] = preprocess(text, cfg["lowercase"], cfg["remove_stopwords"])
    if len(missing):
        _write_cache(cache, path)
    return pd.Series([cache[int(r)] for r in df.row_id], index=df.index)


def _read_cache(path: Path) -> dict:
    """The cached tokens, or an empty dict when the file is missing or broken.
    The cache is only written and read by this code (data/cache/ is git-ignored)."""
    try:
        with open(path, "rb") as f:
            cache = pickle.load(f)
        return cache if isinstance(cache, dict) else {}
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError):
        return {}


def _write_cache(cache: dict, path: Path) -> None:
    """Best effort: every process writes its own temp file, then swaps it in. If two runs
    write at once, one of them wins, and a failure only means tokenizing again next time."""
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except OSError:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


# Settings that change the prepared data. train() checks them when it is given data.
DATA_KEYS = ("data_path", "split_path", "mapping_path", "use_description", "lowercase",
             "remove_stopwords", "min_freq", "max_len", "quick", "quick_fraction", "seed")


def load_labelled(cfg: dict) -> pd.DataFrame:
    """Cleaned articles with their split and merged label."""
    df = data.clean_dataset(data.load_raw(resolve(cfg["data_path"])))
    df = data.attach_split(df, data.load_split(resolve(cfg["split_path"])))
    return data.apply_mapping(df, data.load_mapping(resolve(cfg["mapping_path"])))


def quick_sample(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """The same fraction of every (split, label) group, at least one row each."""
    parts = [g.sample(n=max(1, round(len(g) * fraction)), random_state=seed)
             for _, g in df.groupby(["split", "label"], sort=True)]
    return pd.concat(parts).sort_values("row_id")


@dataclass
class PreparedData:
    train: NewsDataset
    val: NewsDataset
    test: NewsDataset
    vocab: Vocab
    classes: list[str]
    frame: pd.DataFrame          # the rows used, with split, label and tokens
    settings: dict               # the config values the data was built with


def prepare_data(cfg: dict) -> PreparedData:
    df = load_labelled(cfg)
    if cfg["quick"]:
        df = quick_sample(df, cfg["quick_fraction"], cfg["seed"])
    df = df.assign(tokens=tokenize_rows(df, cfg))
    classes = sorted(df.label.unique())
    index = {c: i for i, c in enumerate(classes)}
    vocab = Vocab.build(df.tokens[df.split == "train"], cfg["min_freq"])   # train only

    def make(part: str) -> NewsDataset:
        rows = df[df.split == part]
        return NewsDataset([vocab.encode(t, cfg["max_len"]) for t in rows.tokens],
                           [index[c] for c in rows.label])

    return PreparedData(make("train"), make("val"), make("test"), vocab, classes, df,
                        {k: cfg[k] for k in DATA_KEYS})
