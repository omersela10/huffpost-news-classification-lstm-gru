"""Analysis of the test results: F1 per class, the classes the models confuse, and the
articles that every model gets wrong, with a few of them shown as examples."""

import numpy as np
import pandas as pd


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


def error_examples(table: pd.DataFrame, cols: list[str], articles, classes: list[str],
                   n: int, seed: int) -> pd.DataFrame:
    """A fixed random sample of n articles that every column gets wrong: the text, its
    original category, the true class, the wrong class most of the models gave and how many
    gave it."""
    wrong = table[all_wrong(table, cols)]
    pick = wrong.sample(n=min(n, len(wrong)), random_state=seed).sort_values("row_id")
    frame = articles.frame.set_index("row_id")
    rows = []
    for _, r in pick.iterrows():
        answers = r[cols].astype(int).value_counts()
        rows.append({"row_id": int(r.row_id), "text": frame.text.loc[r.row_id],
                     "original category": frame.category.loc[r.row_id],
                     "true class": classes[int(r.label)],
                     "most models answered": classes[int(answers.index[0])],
                     "models that answered it": f"{answers.iloc[0]} of {len(cols)}"})
    return pd.DataFrame(rows)
