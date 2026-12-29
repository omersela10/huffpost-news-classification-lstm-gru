"""Shared test fixtures: a tiny BERT with its tokenizer in a folder, and a few articles.

Nothing is downloaded, so the tests run in seconds on any PC (Windows, Mac, Linux).
"""

import pandas as pd
import pytest

transformers = pytest.importorskip("transformers", reason="Part B packages not installed")

from part_b.src.config import load_config  # noqa: E402
from part_b.src.data import Articles  # noqa: E402

WORDS = ("politics vote senate travel food recipe movie music star health doctor sleep "
         "business money tech world war police family baby wedding voices black queer").split()
CLASSES = ["A", "B", "C"]


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A saved tiny BERT (2 layers, hidden 32) and a word-level tokenizer for WORDS."""
    folder = tmp_path_factory.mktemp("tiny-bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", *WORDS]
    tokenizer = transformers.BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)})
    tokenizer.save_pretrained(folder)
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, intermediate_size=64,
                                  max_position_embeddings=64)
    transformers.BertModel(cfg).save_pretrained(folder)
    return folder


def _articles(n_per_class: int) -> Articles:
    rows, rid = [], 0
    for split in ("train", "val", "test"):
        for y, label in enumerate(CLASSES):
            for i in range(n_per_class):
                words = WORDS[y * 8:(y + 1) * 8]          # each class has its own words
                text = " ".join(words[(i + j) % 8] for j in range(3 + i % 5))
                rows.append({"row_id": rid, "split": split, "label": label, "y": y,
                             "text": text})
                rid += 1
    return Articles(pd.DataFrame(rows), CLASSES)


@pytest.fixture
def tiny_articles() -> Articles:
    return _articles(6)


@pytest.fixture
def more_articles() -> Articles:
    """Enough steps per epoch for the tiny model to learn (the warmup takes the first 10%)."""
    return _articles(20)


@pytest.fixture
def tiny_cfg(tiny_model_dir, tmp_path) -> dict:
    """Base settings with the tiny model, on the CPU, writing into a temp folder."""
    cfg = load_config()
    cfg.update(model=str(tiny_model_dir), num_labels=len(CLASSES), max_len=16, batch_size=4,
               eval_batch_size=8, max_epochs=2, lr=1e-3, amp=False,
               weights_dir=str(tmp_path / "weights"), results_dir=str(tmp_path / "results"))
    return cfg
