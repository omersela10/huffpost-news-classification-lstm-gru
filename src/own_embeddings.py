"""Our own word vectors: Word2Vec trained on the train part of the news.

The vectors learn only from the train articles (headline + description, the same tokens the
networks read), so the validation and test articles stay unseen. They are written in the GloVe
text format, so they are loaded like the pre-trained vectors (embedding: own-w2v-300d).
"""

import os
import time
from pathlib import Path

import numpy as np

from src import sweep
from src.dataset import prepare_data, resolve
from src.embeddings import OWN_DIMS, OWN_W2V, load_vectors, own_vectors_path


def own_name(quick: bool = False) -> str:
    """300d like GloVe 300d. The QUICK runs use 100d vectors trained on the small sample (its
    train articles are train articles of the full split too, so nothing of val or test leaks)."""
    return "own-w2v-100d" if quick else "own-w2v-300d"


def own_config(cfg: dict) -> dict:
    """The config with our vectors as its embedding (300d, or 100d in QUICK mode)."""
    return {**cfg, "embedding": own_name(cfg["quick"])}


def own_path(cfg: dict) -> Path:
    return own_vectors_path(own_config(cfg))


def train_tokens(cfg: dict) -> list[list[str]]:
    """The tokens of every train article (not cut at max_len)."""
    frame = prepare_data(cfg).frame
    return list(frame.tokens[frame.split == "train"])


def train_word2vec(sentences: list[list[str]], dim: int, min_count: int, workers: int | None = None):
    """A gensim Word2Vec model (min_count = the vocabulary's min_freq). With several workers the
    result differs a little between trainings."""
    from gensim.models import Word2Vec

    workers = workers or min(8, os.cpu_count() or 1)
    return Word2Vec(sentences, vector_size=dim, min_count=min_count, workers=workers, **OWN_W2V)


def save_text(vectors: dict[str, np.ndarray], path: Path) -> None:
    """GloVe text format: one word per line, then its values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for word, vec in vectors.items():
            f.write(word + " " + " ".join(f"{v:.5f}" for v in vec) + "\n")
    tmp.replace(path)                 # a half-written file never has the final name


def ensure_own_vectors(cfg: dict, retrain: bool = False, verbose: bool = True) -> dict:
    """Train our Word2Vec on the train part and save it, unless it is saved already. Returns
    facts about it (path, words, train tokens, seconds). The facts are saved next to the results
    (results/own_embeddings/vectors.csv), so they are shown on any PC."""
    import pandas as pd

    path = own_path(cfg)
    dim = OWN_DIMS[own_name(cfg["quick"])]
    facts = resolve(cfg["results_dir"]) / "own_embeddings" / "vectors.csv"
    if path.exists() and not retrain:
        info = {"path": path}
        if facts.exists():
            saved = pd.read_csv(facts).iloc[0].to_dict()
            if saved["file"] == path.name:
                info.update({k: v for k, v in saved.items() if k != "file"})
        return info
    start = time.perf_counter()
    sentences = train_tokens(cfg)
    if verbose:
        print(f"training Word2Vec {dim}d on {len(sentences):,} train articles", flush=True)
    model = train_word2vec(sentences, dim, cfg["min_freq"])
    save_text({w: model.wv[w] for w in model.wv.index_to_key}, path)
    info = {"words": len(model.wv), "train articles": len(sentences),
            "train tokens": sum(map(len, sentences)), "seconds": round(time.perf_counter() - start, 1)}
    facts.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"file": path.name, **info}]).to_csv(facts, index=False, lineterminator="\n")
    return {"path": path, **info}


def nearest(vectors: dict[str, np.ndarray], word: str, n: int = 6) -> list[str]:
    """The n words with the most similar vector (cosine), among the given vectors."""
    if word not in vectors:
        return []
    words = [w for w in vectors if w != word]
    matrix = np.stack([vectors[w] for w in words])
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
    query = vectors[word] / max(np.linalg.norm(vectors[word]), 1e-9)
    return [words[i] for i in np.argsort(-(matrix @ query))[:n]]


def embedding_configs(net: str, quick: bool = False) -> dict:
    """The best run of the experiments (chosen on validation) with other embeddings: our own
    Word2Vec (with the same seeds as the best run) and random vectors learned while training
    (one seed). Returns {run_name: (embedding, description, config)}, like sweep_configs."""
    configs, results = sweep.run_steps(net, quick=quick)
    table = sweep.sweep_table(configs, results)
    best = configs[sweep.best_run(table[~table.parameter.isin(["seed", "final seed"])])][2]
    seeds = [best["seed"], *(sweep.QUICK_FINAL_SEEDS if quick else sweep.FINAL_SEEDS)]
    own = own_name(quick)
    if best["seed"] in seeds[1:]:
        raise ValueError(f"the best run already has seed {best['seed']}, the extra seeds must differ")
    runs = {}
    for seed in seeds:
        runs.update(sweep.variant_configs(best, [dict(embedding=own, seed=seed)], own))
    runs.update(sweep.variant_configs(best, [dict(embedding="random", embedding_dim=best["embedding_dim"]
                                                  if quick else 300)], "random"))
    return runs


WORDS = ["trump", "obama", "brexit", "covid", "selfie", "tesla", "oscar", "yoga", "wedding"]


def compare_vectors(cfg: dict, glove: str, words: list[str] = WORDS, n_missing: int = 15,
                    retrain: bool = False) -> dict:
    """Our vectors against a pre-trained file, on the network's vocabulary: how many words have a
    vector (and how much of the train text that is), the most frequent words the pre-trained file
    misses, and the nearest neighbours of some words. Saved in results (the vector files are big
    and git-ignored), so it is shown on any PC. Returns {name: DataFrame}."""
    import pandas as pd

    folder = resolve(cfg["results_dir"]) / "own_embeddings"
    files = {k: folder / f"{k}.csv" for k in ("coverage", "missing", "neighbours")}
    if not retrain and all(p.exists() for p in files.values()):
        return {k: pd.read_csv(p) for k, p in files.items()}
    data = prepare_data(cfg)
    counts = pd.Series([w for toks in data.frame.tokens[data.frame.split == "train"] for w in toks]).value_counts()
    vocab = data.vocab.itos[2:]                    # without the padding and unknown tokens
    vocab_set = set(vocab)
    tables = {"coverage": [], "neighbours": {}}
    sets = {}
    for name in (own_name(cfg["quick"]), glove):
        loaded = load_vectors(name, resolve(cfg["embeddings_dir"]), vocab_set,
                              own_path(cfg) if name in OWN_DIMS else None)
        vectors = {w: v for w, v in loaded.items() if w in vocab_set}   # the exact words (no case variants)
        sets[name] = vectors
        tables["coverage"].append({"vectors": name, "vocabulary words": len(vocab),
                                   "with a vector": len(vectors),
                                   "share of words": round(len(vectors) / len(vocab), 4),
                                   "share of train tokens": round(counts[counts.index.isin(vectors)].sum()
                                                                  / counts[counts.index.isin(vocab)].sum(), 4)})
        tables["neighbours"][name] = [", ".join(nearest(vectors, w)) or "(no vector)" for w in words]
    missing = [w for w in counts.index if w in vocab_set and w not in sets[glove]][:n_missing]
    out = {"coverage": pd.DataFrame(tables["coverage"]),
           "missing": pd.DataFrame({"word": missing, "train count": [int(counts[w]) for w in missing]}),
           "neighbours": pd.DataFrame({"word": words, "train count": [int(counts.get(w, 0)) for w in words],
                                       **{f"nearest, {k}": v for k, v in tables["neighbours"].items()}})}
    folder.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        df.to_csv(files[k], index=False, lineterminator="\n")
    return out
