"""Analysis of the test results: F1 per class, the classes the models confuse, and the
articles that every model gets wrong.

The articles every model gets wrong are sorted by hand: a fixed random sample of them is
written once to error_sample.csv, and two people each give every article one kind (KINDS),
without seeing the other's answers. Their agreement is Cohen's kappa (Lecture 6.2): 1 is full
agreement, 0 is what chance alone would give.
File: <results_dir>/analysis/error_sample.csv (written once, never over a filled one). It is
UTF-8 with a byte order mark, so that Excel opens it with the right characters. Saved again
by Excel as plain CSV it is in the Windows code page, which is read too.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from part_b.src.runs import results_dir

KINDS = {
    "label": "the label looks wrong: the text is clearly about another class",
    "several": "the text fits the label and the predicted class both",
    "little": "too little text to tell (very short, or no clear topic)",
    "model": "the label is right and clear: the models are wrong",
}
RATERS = ("rater_1", "rater_2")


def per_class(table: pd.DataFrame, group_cols: dict[str, list[str]], classes: list[str]) -> pd.DataFrame:
    """Test F1 of every class, mean over each group's seeds (one column per group)."""
    from src.final_test import class_f1

    k = len(classes)
    out = {g: np.mean([class_f1(table, c, k) for c in cols], axis=0)
           for g, cols in group_cols.items()}
    return pd.DataFrame(out, index=pd.Index(classes, name="class")).round(4)


def confused_pairs(table: pd.DataFrame, cols: list[str], classes: list[str],
                   n: int = 5) -> pd.DataFrame:
    """The n pairs of classes most often mixed up (both directions together), counted over
    the columns given, as a share of all their test answers."""
    k = len(classes)
    cm = np.zeros((k, k))
    for c in cols:
        part = table[["label", c]].dropna()
        y, p = part.label.to_numpy(dtype=int), part[c].to_numpy(dtype=int)
        cm += np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            rows.append({"class 1": classes[i], "class 2": classes[j],
                         "1 answered as 2": int(cm[i, j]), "2 answered as 1": int(cm[j, i]),
                         "share of answers": (cm[i, j] + cm[j, i]) / cm.sum()})
    out = pd.DataFrame(rows).sort_values("share of answers", ascending=False).head(n)
    out["share of answers"] = (100 * out["share of answers"]).round(2).astype(str) + "%"
    return out.reset_index(drop=True)


def all_wrong(table: pd.DataFrame, cols: list[str]) -> pd.Series:
    """True for the articles that every one of the columns gets wrong."""
    part = table[cols]
    return part.ne(table.label, axis=0).all(axis=1) & part.notna().all(axis=1)


def sample_path(cfg: dict) -> Path:
    return results_dir(cfg) / "analysis" / "error_sample.csv"


def make_error_sample(table: pd.DataFrame, cols: list[str], articles, classes: list[str],
                      n: int, seed: int) -> pd.DataFrame:
    """A fixed random sample of n articles that every column gets wrong: the text, the true
    class, the wrong class most of the models gave and how many gave it, and an empty column
    for each rater."""
    wrong = table[all_wrong(table, cols)]
    pick = wrong.sample(n=min(n, len(wrong)), random_state=seed).sort_values("row_id")
    text = articles.frame.set_index("row_id").text
    rows = []
    for _, r in pick.iterrows():
        answers = r[cols].astype(int).value_counts()
        rows.append({"row_id": int(r.row_id), "text": text.loc[r.row_id],
                     "true class": classes[int(r.label)],
                     "most models answered": classes[int(answers.index[0])],
                     "models that answered it": f"{answers.iloc[0]} of {len(cols)}",
                     **{x: "" for x in RATERS}})
    return pd.DataFrame(rows)


def load_or_make_sample(cfg: dict, table: pd.DataFrame, cols: list[str], articles,
                        classes: list[str], n: int, seed: int) -> pd.DataFrame:
    """The error sample: read when the file is there (the raters may have filled it), else
    made and written."""
    path = sample_path(cfg)
    if path.is_file():
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                return pd.read_csv(path, encoding=encoding, dtype={x: str for x in RATERS},
                                   keep_default_na=False)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"{path} is neither UTF-8 nor Windows text. Save it as CSV UTF-8.")
    sample = make_error_sample(table, cols, articles, classes, n, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    return sample


def agreement(sample: pd.DataFrame) -> dict | None:
    """Cohen's kappa of the two raters, their raw agreement and how many articles each gave
    each kind. None until both have sorted every article. A kind not in KINDS is an error.
    Kappa is None too when both raters used one and the same kind for every article: chance
    then explains everything and kappa is not defined."""
    from sklearn.metrics import cohen_kappa_score

    a, b = (sample[x].fillna("").astype(str).str.strip().str.lower() for x in RATERS)
    if (a == "").any() or (b == "").any():
        return None
    unknown = sorted((set(a) | set(b)) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kinds in the error sample: {unknown}. Use {list(KINDS)}")
    counts = pd.DataFrame({x: s.value_counts() for x, s in zip(RATERS, (a, b))}) \
        .reindex(list(KINDS)).fillna(0).astype(int)
    one_kind = len(set(a) | set(b)) == 1
    return {"kappa": None if one_kind else float(cohen_kappa_score(a, b, labels=list(KINDS))),
            "agreement": float((a == b).mean()), "counts": counts, "articles": len(a)}
