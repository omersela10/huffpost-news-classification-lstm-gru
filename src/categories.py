"""Category merge: evidence for grouping the 42 original categories into 6-8.

Three independent views of how close two categories are:
  1. meaning      - cosine similarity of GloVe centroids (average word vector)
  2. vocabulary   - cosine similarity of class-level TF-IDF vectors
  3. confusion    - how often a baseline classifier (TF-IDF + linear SVM,
                    cross-validated) mistakes one category for the other
Plus tools to cluster each view, compare them, and score a candidate mapping
(class balance + how separable the merged classes are for a simple model).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.embeddings import mean_vector
from src.preprocess import _stopword_set

# Step A: the same HuffPost section under different names over the years
# (EDA: per-year table + highest TF-IDF similarity). Merged before any analysis.
STEP_A_GROUPS = {
    "WORLDPOST": ["WORLDPOST", "THE WORLDPOST"],
    "ARTS & CULTURE": ["ARTS", "ARTS & CULTURE", "CULTURE & ARTS"],
    "PARENTING": ["PARENTING", "PARENTS"],
    "STYLE & BEAUTY": ["STYLE", "STYLE & BEAUTY"],
    "FOOD & DRINK": ["FOOD & DRINK", "TASTE"],
    "ENVIRONMENT": ["ENVIRONMENT", "GREEN"],
}


def step_a_mapping(categories) -> dict[str, str]:
    """Original category -> Step A group (unchanged if not in a group)."""
    reverse = {c: group for group, members in STEP_A_GROUPS.items() for c in members}
    return {c: reverse.get(c, c) for c in sorted(set(categories))}


# --------------------------------------------------------------------------
# View 1: meaning (GloVe centroids)
# --------------------------------------------------------------------------

def glove_centroid_similarity(df: pd.DataFrame, vectors: dict, col: str) -> pd.DataFrame:
    """Cosine similarity of per-category average GloVe vectors.

    Each article -> mean vector of its content words (stopwords and tokens
    without letters removed, otherwise every centroid looks alike), and each
    category -> mean of its article vectors.
    """
    stop = _stopword_set()
    centroids = {}
    for cat, group in df.groupby(col):
        article_vecs = [v for tokens in group.tokens
                        if (v := mean_vector([t for t in tokens if t not in stop
                                              and any(ch.isalpha() for ch in t)],
                                             vectors)) is not None]
        if not article_vecs:
            raise ValueError(f"no article of {cat!r} has a word with a GloVe vector")
        centroids[cat] = np.mean(article_vecs, axis=0)
    names = sorted(centroids)
    m = np.stack([centroids[n] for n in names])
    m -= m.mean(axis=0)  # remove the direction shared by all news text
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return pd.DataFrame(m @ m.T, index=names, columns=names)


# --------------------------------------------------------------------------
# View 3: confusion of a simple cross-validated classifier
# --------------------------------------------------------------------------

def unigrams_bigrams(tokens: list[str]) -> list[str]:
    """Features for the baseline: the tokens plus every pair of neighbours.

    A module-level function (not a lambda) so the model can be sent to the
    parallel cross-validation workers on every OS.
    """
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


def baseline_model(C: float = 0.5):
    """TF-IDF (words + word pairs) -> linear SVM: a fast, strong text baseline."""
    vectorizer = TfidfVectorizer(analyzer=unigrams_bigrams, min_df=2, sublinear_tf=True)
    return make_pipeline(vectorizer, LinearSVC(C=C))


def cv_predict(token_lists, y, folds: int = 5, seed: int = 42,
               n_jobs: int | None = -1) -> np.ndarray:
    """Out-of-fold predictions of the baseline model.

    Every article is predicted by a model that did not see it, and the TF-IDF
    vocabulary / IDF are learned inside each fold from its training part only,
    so the confusion and F1 numbers are not optimistic. n_jobs=-1 uses all CPU
    cores (at most one per fold).
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(baseline_model(), list(token_lists), y, cv=cv, n_jobs=n_jobs)


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels)


def confusion_similarity(cm: pd.DataFrame) -> pd.DataFrame:
    """Symmetric confusion rate: mean of P(predict j | true i) and P(i | j)."""
    if (cm.sum(axis=1) == 0).any():
        raise ValueError("every category needs at least one article")
    rates = cm.div(cm.sum(axis=1), axis=0).values
    sym = (rates + rates.T) / 2
    np.fill_diagonal(sym, 1.0)
    return pd.DataFrame(sym, index=cm.index, columns=cm.columns)


# --------------------------------------------------------------------------
# Comparing views and clustering
# --------------------------------------------------------------------------

def top_pairs(sim: pd.DataFrame, n: int = 15) -> pd.Series:
    """Most similar distinct category pairs, each pair once (upper triangle)."""
    upper = np.triu(np.ones(sim.shape, dtype=bool), k=1)
    # dropna: pandas >= 3 keeps the masked (NaN) cells in stack()
    return sim.where(upper).stack().dropna().sort_values(ascending=False).head(n)


def _rank_normalize(sim: pd.DataFrame) -> pd.DataFrame:
    """Off-diagonal values -> percentile ranks in [0, 1], so views with
    different scales (cosine vs. confusion rate) can be compared / averaged."""
    upper = np.triu(np.ones(sim.shape, dtype=bool), k=1)
    values = sim.values[upper]
    ranks = pd.Series(values).rank(pct=True).values
    out = np.ones(sim.shape)
    out[upper] = ranks
    out.T[upper] = ranks
    return pd.DataFrame(out, index=sim.index, columns=sim.columns)


def combined_similarity(views: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average of the rank-normalized views (same index order required)."""
    names = sorted(next(iter(views.values())).index)
    ranked = [_rank_normalize(v.loc[names, names]) for v in views.values()]
    return sum(ranked) / len(ranked)


def cluster(sim: pd.DataFrame, k: int, method: str = "average") -> pd.Series:
    """Agglomerative clustering on distance = 1 - similarity, into k clusters."""
    labels = fcluster(_linkage(sim, method), t=k, criterion="maxclust")
    return pd.Series(labels, index=sim.index, name=f"k={k}")


def pairs_by_agreement(views: dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """For each pair of categories: in how many views they share a cluster."""
    clusters = {name: cluster(sim, k) for name, sim in views.items()}
    names = sorted(next(iter(views.values())).index)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            together = [v for v, c in clusters.items() if c[a] == c[b]]
            if together:
                rows.append({"category A": a, "category B": b,
                             "views agreeing": len(together),
                             "which views": ", ".join(together)})
    return (pd.DataFrame(rows).sort_values(["views agreeing", "category A"],
                                           ascending=[False, True])
            .reset_index(drop=True))


# --------------------------------------------------------------------------
# Scoring a candidate mapping
# --------------------------------------------------------------------------

def balance_table(labels: pd.Series) -> pd.DataFrame:
    counts = labels.value_counts()
    return pd.DataFrame({"articles": counts, "%": (100 * counts / len(labels)).round(1)})


def score_mapping(token_lists, categories: pd.Series, mapping: dict[str, str],
                  **cv_kwargs) -> dict:
    """Balance + separability of a mapping with the baseline model (cross-validated)."""
    missing = sorted(set(categories) - set(mapping))
    if missing:
        raise KeyError(f"categories missing from the mapping: {missing}")
    y = categories.map(mapping)
    pred = cv_predict(token_lists, y, **cv_kwargs)
    counts = y.value_counts()
    per_class = f1_score(y, pred, average=None, labels=counts.index)
    return {
        "classes": len(counts),
        "largest %": round(100 * counts.max() / len(y), 1),
        "smallest %": round(100 * counts.min() / len(y), 1),
        "largest / smallest": round(counts.max() / counts.min(), 2),
        "baseline macro-F1": round(f1_score(y, pred, average="macro"), 3),
        "baseline accuracy": round(float((pred == y).mean()), 3),
        "worst class": f"{counts.index[per_class.argmin()]} ({per_class.min():.2f})",
        "per-class F1": dict(zip(counts.index, per_class.round(3))),
    }


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def _linkage(sim: pd.DataFrame, method: str = "average"):
    return linkage(squareform(1 - sim.values, checks=False), method=method)


def cut_height(z, k: int) -> float:
    """A tree height at which the linkage z has exactly k clusters."""
    return (z[-k, 2] + z[-(k - 1), 2]) / 2


def leaf_order(sim: pd.DataFrame) -> list[str]:
    """Categories in dendrogram order (similar ones next to each other)."""
    return list(sim.index[leaves_list(_linkage(sim))])


def plot_dendrogram(sim: pd.DataFrame, title: str, k_lines=(6, 7, 8)):
    z = _linkage(sim)
    fig, ax = plt.subplots(figsize=(9, 11))
    dendrogram(z, labels=list(sim.index), orientation="right", ax=ax,
               color_threshold=z[-(k_lines[0] - 1), 2], leaf_font_size=9)
    for k in k_lines:
        h = cut_height(z, k)
        ax.axvline(h, ls="--", lw=0.8, color="gray")
        ax.text(h, ax.get_ylim()[1], f" k={k}", rotation=90, va="top", fontsize=8)
    ax.set(title=title, xlabel="distance (1 - similarity)")
    return fig


def plot_similarity(sim: pd.DataFrame, title: str, order=None):
    order = order if order is not None else sim.index
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(sim.loc[order, order], cmap="viridis", square=True,
                xticklabels=True, yticklabels=True, ax=ax)
    ax.tick_params(labelsize=7)
    ax.set(title=title, xlabel="", ylabel="")
    return fig


def plot_balance(before: pd.DataFrame, after: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [3, 2]})
    for ax, table, title in [(axes[0], before, "42 original categories"),
                             (axes[1], after, f"{len(after)} merged categories")]:
        ax.barh(table.index[::-1], table["%"][::-1], color="#4C72B0")
        ax.set(title=title, xlabel="% of articles")
        ax.tick_params(axis="y", labelsize=7 if len(table) > 20 else 9)
    fig.tight_layout()
    return fig


def save_fig(fig, name: str, out_dir: str | Path = "results/figures/categories") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
