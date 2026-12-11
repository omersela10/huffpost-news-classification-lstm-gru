"""Word vocabulary: token -> id. Built from the training texts only."""

import json
from collections import Counter
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1


class Vocab:
    def __init__(self, itos: list[str], counts: Counter | None = None):
        if itos[:2] != [PAD, UNK]:
            raise ValueError(f"the first two tokens must be {PAD}, {UNK}")
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.counts = counts or Counter()

    @classmethod
    def build(cls, token_lists, min_freq: int = 2) -> "Vocab":
        """Words seen at least min_freq times, most frequent first (ties alphabetical)."""
        counts = Counter(t for tokens in token_lists for t in tokens)
        words = sorted((w for w, n in counts.items() if n >= min_freq),
                       key=lambda w: (-counts[w], w))
        return cls([PAD, UNK, *words], counts)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int | None = None) -> list[int]:
        """Token ids, cut to max_len. An empty text becomes [<unk>] (length 1)."""
        ids = [self.stoi.get(t, UNK_ID) for t in tokens[:max_len]]
        return ids or [UNK_ID]

    def token_coverage(self) -> float:
        """Share of the training tokens that are in the vocabulary."""
        total = sum(self.counts.values())
        known = sum(n for w, n in self.counts.items() if w in self.stoi)
        return known / total if total else 0.0

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
