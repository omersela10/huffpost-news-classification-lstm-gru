"""Exploratory data analysis (EDA): one function per analysis.

Analysis functions return DataFrames / dicts (numbers for the report).
plot_* functions return a matplotlib Figure. save_fig writes figures to
results/figures/eda/. The final notebook imports these instead of copying code.
"""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data import load_raw
from src.preprocess import _stopword_set, build_text, preprocess

# --------------------------------------------------------------------------
# Loading and quality
# --------------------------------------------------------------------------

def load_dataset(path: str | Path) -> pd.DataFrame:
    """Same as src.data.load_raw (kept so the EDA notebook reads naturally)."""
    return load_raw(path)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of empty fields and duplicates."""
    head_empty = df.headline.str.strip() == ""
    desc_empty = df.short_description.str.strip() == ""
    pair = df.headline.str.strip() + "\x00" + df.short_description.str.strip()
    pair_lower = pair.str.lower()
    has_text = ~(head_empty & desc_empty)  # rows with no text are not "the same article"
    dup_pair_conflict = (df[has_text].assign(pair=pair[has_text]).groupby("pair")
                         .category.nunique().gt(1).sum())
    rows = {
        "rows": len(df),
        "empty headline": head_empty.sum(),
        "empty short_description": desc_empty.sum(),
        "both empty": (head_empty & desc_empty).sum(),
        "empty authors": (df.authors.str.strip() == "").sum(),
        "duplicate link (extra copies)": df.link.duplicated().sum(),
        "duplicate headline+description (extra copies)": pair.duplicated().sum(),
        "  ... same ignoring case": pair_lower.duplicated().sum(),
        "duplicate articles with DIFFERENT categories (groups)": dup_pair_conflict,
        "duplicate headline only (extra copies)": df.headline.duplicated().sum(),
    }
    out = pd.DataFrame({"count": rows})
    out["% of rows"] = (100 * out["count"] / len(df)).round(2)
    return out


_NOISE_PATTERNS = {
    "URL": r"https?://\S+|\bwww\.[\w-]+\.\S+",
    "HTML entity (&amp; ...)": r"&[a-z]+;|&#\d+;",
    "HTML tag": r"<[a-z/][^>]*>",
    "curly quotes": r"[\u2018\u2019\u201c\u201d]",
    "dash (en / em / horizontal bar)": r"[\u2013\u2014\u2015]",
    "invisible / special space (no-break, zero-width, BOM, soft hyphen)": r"[\u00a0\u00ad\u200b-\u200f\u2028\u2029\ufeff]",
    "accented letter": r"[\u00c0-\u017f]",
    "emoji / symbol": r"[\U0001f000-\U0001faff\u2600-\u27bf]",
    "hashtag": r"#\w",
    "@mention": r"@\w",
    "digit": r"\d",
}


def noise_report(texts: pd.Series) -> pd.DataFrame:
    """How many texts contain each kind of noise (decides cleaning steps)."""
    rows = {}
    for name, pattern in _NOISE_PATTERNS.items():
        hit = texts.str.contains(pattern, regex=True)
        rows[name] = {"texts": int(hit.sum()), "% of texts": round(100 * hit.mean(), 2),
                      "example": texts[hit].iloc[0][:90] if hit.any() else ""}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------
# Tokens and lengths
# --------------------------------------------------------------------------

# (headline, description, lowercase) -> (tokens, headline length, description length).
# The analysis parts tokenize the same articles again and again (~2 minutes each time on a
# CPU): the second time an article is looked up here. The token lists are shared, never changed.
_TOKEN_CACHE: dict = {}


def _article_tokens(headline: str, description: str, lowercase: bool):
    key = (headline, description, lowercase)
    if key not in _TOKEN_CACHE:
        _TOKEN_CACHE[key] = (preprocess(build_text(headline, description), lowercase=lowercase),
                             len(preprocess(headline, lowercase)),
                             len(preprocess(description, lowercase)))
    return _TOKEN_CACHE[key]


def add_tokens(df: pd.DataFrame, lowercase: bool = True) -> pd.DataFrame:
    """Add model text + tokens + token counts (headline, description, both)."""
    df = df.copy()
    df["text"] = [build_text(h, d) for h, d in zip(df.headline, df.short_description)]
    found = [_article_tokens(h, d, lowercase) for h, d in zip(df.headline, df.short_description)]
    df["tokens"] = [f[0] for f in found]
    df["len_headline"] = [f[1] for f in found]
    df["len_description"] = [f[2] for f in found]
    df["len_text"] = df.tokens.str.len()
    return df


def length_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Token-length percentiles for headline, description and model text."""
    cols = {"headline": "len_headline", "description": "len_description",
            "headline + description": "len_text"}
    q = [0.5, 0.9, 0.95, 0.99]
    out = {}
    for name, col in cols.items():
        s = df[col]
        if name == "description":
            s = s[s > 0]  # ignore empty descriptions
        out[name] = {"mean": s.mean(), **{f"p{int(x*100)}": s.quantile(x) for x in q},
                     "max": s.max()}
    return pd.DataFrame(out).T.round(1)


def coverage_at_max_len(lengths: pd.Series, max_lens=(16, 32, 48, 64, 96, 128)) -> pd.DataFrame:
    """For each max_len: % of texts not truncated, % of tokens kept."""
    total = lengths.sum()
    rows = {m: {"texts fully kept %": round(100 * (lengths <= m).mean(), 2),
                "tokens kept %": round(100 * np.minimum(lengths, m).sum() / total, 2)}
            for m in max_lens}
    return pd.DataFrame(rows).T.rename_axis("max_len")


# --------------------------------------------------------------------------
# Categories
# --------------------------------------------------------------------------

def category_counts(df: pd.DataFrame, col: str = "category") -> pd.DataFrame:
    counts = df[col].value_counts()
    return pd.DataFrame({"count": counts, "%": (100 * counts / len(df)).round(2)})


def category_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Articles per category per year (rows = categories, by size)."""
    table = pd.crosstab(df.category, df.date.dt.year)
    return table.loc[table.sum(axis=1).sort_values(ascending=False).index]


# --------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W\d_]")  # any letter, any case / alphabet
_CLITICS = frozenset({"'s", "n't", "'re", "'m", "'ve", "'ll", "'d"})


def _is_word(token: str) -> bool:
    """A real word: has a letter and is not a clitic split off by the tokenizer."""
    return bool(_WORD_RE.search(token)) and token.lower() not in _CLITICS


def word_counts(token_lists, remove_stopwords: bool = False,
                words_only: bool = False) -> Counter:
    stop = _stopword_set() if remove_stopwords else frozenset()
    counter = Counter()
    for tokens in token_lists:
        counter.update(t for t in tokens
                       if t not in stop and (not words_only or _is_word(t)))
    return counter


def top_words(token_lists, n: int = 20, remove_stopwords: bool = False) -> pd.DataFrame:
    counter = word_counts(token_lists, remove_stopwords, words_only=True)
    return pd.DataFrame(counter.most_common(n), columns=["word", "count"])


def top_words_by_category(df: pd.DataFrame, n: int = 10,
                          remove_stopwords: bool = True) -> pd.DataFrame:
    """Most frequent words per category (one row per category)."""
    out = {}
    for cat, group in df.groupby("category"):
        counter = word_counts(group.tokens, remove_stopwords, words_only=True)
        out[cat] = ", ".join(w for w, _ in counter.most_common(n))
    return pd.DataFrame({"top words": out})


def category_tfidf(df: pd.DataFrame, n: int = 10, min_df: int = 2, col: str = "category"):
    """Class-level TF-IDF: each category = one document of all its articles.

    Returns (top terms per category, category x category cosine similarity).
    The similarity matrix is one of the views used for the category merge.
    """
    docs = df.groupby(col).tokens.apply(
        lambda lists: " ".join(t for tokens in lists for t in tokens if _is_word(t)))
    vec = TfidfVectorizer(stop_words=sorted(_stopword_set()), min_df=min_df,
                          sublinear_tf=True, token_pattern=r"\S+")
    matrix = vec.fit_transform(docs.values)
    vocab = np.array(vec.get_feature_names_out())
    top = {cat: ", ".join(vocab[np.argsort(row.toarray().ravel())[::-1][:n]])
           for cat, row in zip(docs.index, matrix)}
    sim = pd.DataFrame(cosine_similarity(matrix), index=docs.index, columns=docs.index)
    return pd.DataFrame({"top TF-IDF terms": top}), sim


# --------------------------------------------------------------------------
# Vocabulary and embeddings coverage
# --------------------------------------------------------------------------

def vocab_vs_min_freq(counter: Counter, thresholds=(1, 2, 3, 5, 10, 20)) -> pd.DataFrame:
    """Vocabulary size and % of all tokens covered, per min_freq."""
    counts = np.array(list(counter.values()))
    total = counts.sum()
    rows = {m: {"vocab size": int((counts >= m).sum()),
                "tokens covered %": round(100 * counts[counts >= m].sum() / total, 2)}
            for m in thresholds}
    return pd.DataFrame(rows).T.rename_axis("min_freq")


def glove_vocab(path: str | Path) -> set[str]:
    """Words of a GloVe text file (first field of each line)."""
    with open(path, encoding="utf-8") as f:
        return {line.split(" ", 1)[0] for line in f}


def word2vec_vocab(path: str | Path) -> set[str]:
    """Words of a binary word2vec file, without loading the 3.6 GB of vectors."""
    words = set()
    with open(path, "rb") as f:
        n_words, dim = map(int, f.readline().split())
        vec_bytes = 4 * dim
        for _ in range(n_words):
            word = bytearray()
            while (ch := f.read(1)) != b" ":
                if ch != b"\n":
                    word += ch
            words.add(word.decode("utf-8", errors="ignore"))
            f.seek(vec_bytes, 1)
    return words


def oov_report(counter: Counter, vocabs: dict[str, set[str]],
               min_freq: int = 1) -> pd.DataFrame:
    """OOV rate per embedding: by word type and by token (frequency-weighted).

    Only word types seen at least min_freq times are counted, in the numerator
    and in the denominator (= the vocabulary the model would actually have).
    """
    items = [(w, c) for w, c in counter.items() if c >= min_freq]
    total_tokens = sum(c for _, c in items)
    rows = {}
    for name, vocab in vocabs.items():
        missing = [(w, c) for w, c in items if w not in vocab]
        rows[name] = {
            "vocab types": len(items),
            "OOV types %": round(100 * len(missing) / len(items), 2),
            "OOV tokens %": round(100 * sum(c for _, c in missing) / total_tokens, 2),
            "most frequent OOV": ", ".join(w for w, _ in
                                           sorted(missing, key=lambda x: -x[1])[:12]),
        }
    return pd.DataFrame(rows).T


def compare_tokenizers(texts, tokenizers: dict, vocab: set[str],
                       example: str) -> pd.DataFrame:
    """Compare tokenizers on the same cleaned texts.

    Per tokenizer: % of tokens missing from the embedding vocabulary, number of
    distinct tokens, speed, and how it splits one example sentence. A lower OOV
    rate is not automatically better: a tokenizer that cuts words into tiny
    pieces (isn ' t) finds every piece in the vocabulary but loses the meaning.
    """
    import time
    rows = {}
    for name, fn in tokenizers.items():
        start = time.perf_counter()
        token_lists = [fn(t) for t in texts]
        seconds = time.perf_counter() - start
        counts = Counter(t for tokens in token_lists for t in tokens)
        total = sum(counts.values())
        missing = sum(c for w, c in counts.items() if w not in vocab)
        rows[name] = {
            "OOV tokens %": round(100 * missing / total, 2),
            "distinct tokens": len(counts),
            "microsec per text": round(1e6 * seconds / len(texts)),
            "example": " | ".join(fn(example)),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

sns.set_theme(style="whitegrid", context="notebook")


def save_fig(fig, name: str, out_dir: str | Path = "results/figures/eda") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_category_counts(counts: pd.DataFrame, title: str = "Articles per category"):
    fig, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(counts))))
    ax.barh(counts.index[::-1], counts["count"][::-1], color="#4C72B0")
    for y, (c, p) in enumerate(zip(counts["count"][::-1], counts["%"][::-1])):
        ax.text(c, y, f" {p:.1f}%", va="center", fontsize=8)
    ax.set(title=title, xlabel="articles")
    ax.margins(x=0.1)
    return fig


def plot_category_by_year(table: pd.DataFrame):
    share = table.div(table.sum(axis=0), axis=1) * 100  # % of each year's articles
    fig, ax = plt.subplots(figsize=(11, max(5, 0.3 * len(table))))
    sns.heatmap(share, cmap="Blues", annot=table.where(table > 0).fillna(0).astype(int),
                fmt="d", annot_kws={"size": 6}, cbar_kws={"label": "% of the year's articles"},
                ax=ax)
    ax.set(title="Articles per category per year (numbers = count, color = share of year)",
           xlabel="year", ylabel="")
    return fig


def plot_lengths(df: pd.DataFrame, max_len: int | None = None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    specs = [("len_headline", "headline"), ("len_description", "description (non-empty)"),
             ("len_text", "headline + description")]
    for ax, (col, name) in zip(axes, specs):
        s = df[col]
        if col == "len_description":
            s = s[s > 0]
        ax.hist(s.clip(upper=s.quantile(0.999)), bins=60, color="#4C72B0")
        ax.axvline(s.mean(), color="k", ls="--", lw=1, label=f"mean {s.mean():.1f}")
        ax.axvline(s.quantile(0.99), color="r", ls=":", lw=1,
                   label=f"p99 {s.quantile(0.99):.0f}")
        if max_len and col == "len_text":
            ax.axvline(max_len, color="g", lw=1.5, label=f"max_len {max_len}")
        ax.set(title=name, xlabel="tokens", ylabel="articles")
        ax.legend()
    fig.suptitle("Text length in tokens")
    fig.tight_layout()
    return fig


def plot_length_by_category(df: pd.DataFrame):
    order = df.groupby("category").len_text.median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 10))
    sns.boxplot(data=df, y="category", x="len_text", order=order, showfliers=False,
                color="#4C72B0", ax=ax)
    ax.set(title="Tokens per article (headline + description) by category",
           xlabel="tokens", ylabel="")
    return fig


def plot_top_words(with_stop: pd.DataFrame, without_stop: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, data, title in [(axes[0], with_stop, "with stopwords"),
                            (axes[1], without_stop, "without stopwords")]:
        ax.barh(data.word[::-1], data["count"][::-1], color="#4C72B0")
        ax.set(title=f"Most frequent words ({title})", xlabel="count")
    fig.tight_layout()
    return fig


def plot_vocab_curve(table: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(table.index, table["vocab size"], "o-", color="#4C72B0")
    ax1.set(xscale="log", xlabel="min_freq", ylabel="vocabulary size",
            title="Vocabulary size vs. min_freq")
    ax1.set_xticks(table.index, labels=table.index)
    ax2 = ax1.twinx()
    ax2.plot(table.index, table["tokens covered %"], "s--", color="#DD8452")
    ax2.set_ylabel("tokens covered %", color="#DD8452")
    ax2.grid(False)
    return fig


def plot_similarity(sim: pd.DataFrame, title: str):
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    dist = squareform(1 - sim.values, checks=False)
    order = leaves_list(linkage(dist, method="average"))
    sim = sim.iloc[order, order]
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(sim, cmap="viridis", square=True, xticklabels=True, yticklabels=True,
                cbar_kws={"label": "cosine similarity"}, ax=ax)
    ax.tick_params(labelsize=7)
    ax.set(title=title, xlabel="", ylabel="")
    return fig
