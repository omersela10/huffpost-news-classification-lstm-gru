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


# --------------------------------------------------------------------------
# Embedding matrix for a vocabulary
# --------------------------------------------------------------------------

EMBEDDING_FILES = {
    "glove-6b-50d": "glove.6B.50d.txt",
    "glove-6b-100d": "glove.6B.100d.txt",
    "glove-6b-200d": "glove.6B.200d.txt",
    "glove-6b-300d": "glove.6B.300d.txt",
    "word2vec-google-news": "GoogleNews-vectors-negative300.bin",
}


def _variants(word: str) -> list[str]:
    """Spellings to look up. Word2Vec is case-sensitive, our tokens may be lowercase."""
    return list(dict.fromkeys([word, word.lower(), word.capitalize(), word.upper()]))


def load_word2vec(path: str | Path, words: set[str] | None = None) -> dict[str, np.ndarray]:
    """Read word2vec binary vectors. With `words`, keep only those words.

    Reads the file one vector at a time, so memory holds only the kept vectors
    (loading all of GoogleNews at once needs ~3.6 GB). Format: a header line
    "<count> <dims>", then per word: the word, a space, dims float32 values.
    """
    vectors = {}
    with open(path, "rb") as f:
        count, dims = map(int, f.readline().split())
        size = 4 * dims
        for _ in range(count):
            chars = bytearray()
            while (ch := f.read(1)) != b" ":
                if not ch:
                    raise ValueError(f"{path}: file ends in the middle of a word")
                if ch != b"\n":                          # some files end each vector with a newline
                    chars += ch
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError(f"{path}: file ends in the middle of a vector")
            word = chars.decode("utf-8", errors="replace")
            if words is None or word in words:
                vectors[word] = np.frombuffer(raw, dtype="<f4").copy()
    return vectors


def load_vectors(name: str, embeddings_dir: str | Path, words: set[str]) -> dict[str, np.ndarray]:
    """Pre-trained vectors for `words` (and their case variants)."""
    path = Path(embeddings_dir) / EMBEDDING_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it with: "
                                f"python scripts/download_embeddings.py --names "
                                f"{'word2vec-google-news' if 'word2vec' in name else 'glove-6b'}")
    wanted = {v for w in words for v in _variants(w)}
    loader = load_word2vec if name.startswith("word2vec") else load_glove
    return loader(path, wanted)


def build_embedding_matrix(itos: list[str], vectors: dict[str, np.ndarray], dim: int,
                           seed: int = 42, pad_id: int = 0) -> tuple[np.ndarray, float, np.ndarray]:
    """Row i = vector of itos[i]. Words without a vector get a random one with the
    same scale as the found vectors, and the padding row is zero.
    Returns the matrix, the share of vocabulary words (not counting <pad> and <unk>)
    that have a vector, and a mask of the rows that hold a pre-trained vector."""
    rng = np.random.default_rng(seed)
    found = {}
    for i, word in enumerate(itos):
        if i == pad_id:
            continue
        vec = next((vectors[v] for v in _variants(word) if v in vectors), None)
        if vec is not None:
            if len(vec) != dim:
                raise ValueError(f"vector for {word!r} has {len(vec)} dims, expected {dim}")
            found[i] = vec
    std = float(np.std(np.stack(list(found.values())))) if found else 0.1
    matrix = rng.normal(0.0, std, size=(len(itos), dim)).astype(np.float32)
    for i, vec in found.items():
        matrix[i] = vec
    matrix[pad_id] = 0.0
    words = [i for i, w in enumerate(itos) if i != pad_id and w != "<unk>"]
    pretrained = np.zeros(len(itos), dtype=bool)
    pretrained[list(found)] = True
    return matrix, sum(i in found for i in words) / max(1, len(words)), pretrained
