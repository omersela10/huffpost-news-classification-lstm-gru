"""Dataset loading and cleaning shared by every stage (EDA, category merge, training)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the JSON Lines file. row_id = line number (stable key for splits)."""
    df = pd.read_json(path, lines=True)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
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
    """Add the merged label column. Fails loudly if a category is not mapped."""
    missing = sorted(set(df[col]) - set(mapping))
    if missing:
        raise KeyError(f"categories missing from the mapping: {missing}")
    df = df.copy()
    df[out] = df[col].map(mapping)
    return df


# --------------------------------------------------------------------------
# Train / validation / test split
# --------------------------------------------------------------------------

SPLITS = ("train", "val", "test")


def _group_keys(df: pd.DataFrame, group_col: str) -> pd.Series:
    """Normalized group key per row. An empty value gets its own group."""
    key = df[group_col].str.strip().str.lower()
    return key.where(key != "", "\x00row-" + df.row_id.astype(str))


def split_dataset(df: pd.DataFrame, val_size: float = 0.1, test_size: float = 0.1,
                  seed: int = 42, stratify_col: str = "category",
                  group_col: str | None = "headline") -> pd.DataFrame:
    """Assign every row to train / val / test. Returns columns row_id, split.

    - Stratified by `stratify_col` (the ORIGINAL category, so the split stays
      valid if the category mapping changes, and every merged class is then
      stratified too).
    - Grouped by `group_col`: rows with the same (normalized) headline always
      land in the same part, so a recurring headline ("Sunday Roundup") seen in
      train is never rewarded in validation / test. A group is stratified by
      its most frequent category. None = no grouping.
    """
    from sklearn.model_selection import train_test_split

    if not df.row_id.is_unique:
        raise ValueError("row_id must be unique")
    if df[stratify_col].isna().any() or (group_col is not None and df[group_col].isna().any()):
        raise ValueError(f"{stratify_col} / {group_col} must not be missing")
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("val_size and test_size must be in (0, 1) with a sum below 1")
    if group_col is None:
        key = "\x00row-" + df.row_id.astype(str)
    else:
        key = _group_keys(df, group_col)
    # Each group's most frequent label (ties: alphabetically first), vectorized
    counts = (pd.DataFrame({"key": key.values, "label": df[stratify_col].values})
              .value_counts().rename("n").reset_index()
              .sort_values(["key", "n", "label"], ascending=[True, False, True]))
    groups = counts.drop_duplicates("key").set_index("key").label
    try:
        rest, test = train_test_split(groups.index.values, test_size=test_size,
                                      stratify=groups.values, random_state=seed)
        train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                      stratify=groups.loc[rest].values, random_state=seed)
    except ValueError as e:  # a class with too few groups to stratify
        raise ValueError(f"cannot stratify the split: {e}") from e
    part = pd.Series("train", index=groups.index)
    part[val] = "val"
    part[test] = "test"
    return (pd.DataFrame({"row_id": df.row_id.values, "split": key.map(part).values})
            .sort_values("row_id").reset_index(drop=True))


def save_split(split: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # "\n" on every OS, so re-running on Windows does not rewrite the committed file
    split[["row_id", "split"]].to_csv(path, index=False, lineterminator="\n")


def load_split(path: str | Path) -> pd.DataFrame:
    """Read a split file and check it: unique row ids, known split names."""
    split = pd.read_csv(path, dtype={"row_id": "int64", "split": "string"})
    if list(split.columns) != ["row_id", "split"]:
        raise ValueError(f"{path}: expected columns row_id, split")
    if split.row_id.duplicated().any():
        raise ValueError(f"{path}: duplicate row_id")
    unknown = set(split.split) - set(SPLITS)
    if unknown:
        raise ValueError(f"{path}: unknown split names {sorted(unknown)}")
    return split


def attach_split(df: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """Add the split column. Every row of df must be in the split file."""
    extra = len(set(split.row_id) - set(df.row_id))
    if extra:
        raise ValueError(f"{extra} row ids in the split file are not in the data - "
                         "was it made from different data or cleaning?")
    out = df.merge(split, on="row_id", how="left", validate="one_to_one")
    missing = out.split.isna().sum()
    if missing:
        raise ValueError(f"{missing} rows are not in the split file - "
                         "was it made from different data or cleaning?")
    return out
