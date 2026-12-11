"""Pre-trained word vectors (GloVe text format)."""

from pathlib import Path

import numpy as np


def load_glove(path: str | Path, words: set[str] | None = None) -> dict[str, np.ndarray]:
    """Read GloVe vectors. With `words`, keep only those words (fast, small)."""
    vectors = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, rest = line.split(" ", 1)
            if words is None or word in words:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    return vectors


def mean_vector(tokens, vectors: dict[str, np.ndarray]) -> np.ndarray | None:
    """Average vector of the tokens that have one (None if none has)."""
    found = [vectors[t] for t in tokens if t in vectors]
    return np.mean(found, axis=0) if found else None
