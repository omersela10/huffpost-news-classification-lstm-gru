"""Dataset loading and cleaning shared by every stage (EDA, category merge, training)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the JSON Lines file; row_id = line number (stable key for splits)."""
    df = pd.read_json(path, lines=True)
    df.insert(0, "row_id", np.arange(len(df)))
    for col in ("headline", "short_description", "authors", "category", "link"):
        df[col] = df[col].fillna("").astype(str)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with no text and exact duplicate articles (keep the first copy).

    A duplicate = same headline + short_description after stripping spaces.
    Done before any split so copies of one article cannot end up in train and
    test. The data is sorted newest first, so the most recent copy is kept -
    also for the 14 articles that HuffPost filed under two different
    categories (the newest category wins).
    """
    head = df.headline.str.strip()
    desc = df.short_description.str.strip()
    has_text = (head != "") | (desc != "")
    duplicate = (head + "\x00" + desc).duplicated(keep="first")
    return df[has_text & ~duplicate].reset_index(drop=True)


def load_mapping(path: str | Path) -> dict[str, str]:
    """Category mapping file: {"original category": "merged category"}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["mapping"]


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str],
                  col: str = "category", out: str = "label") -> pd.DataFrame:
    """Add the merged label column; fails loudly if a category is not mapped."""
    missing = sorted(set(df[col]) - set(mapping))
    if missing:
        raise KeyError(f"categories missing from the mapping: {missing}")
    df = df.copy()
    df[out] = df[col].map(mapping)
    return df
