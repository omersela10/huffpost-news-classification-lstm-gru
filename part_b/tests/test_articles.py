"""part_b/src/data.py: the articles, tokenizing and dynamic padding."""

import json

import pytest
import torch

from part_b.src.config import ROOT, load_config
from part_b.src.data import encode, load_articles, make_loader, split_sizes, token_lengths
from part_b.src.models import load_tokenizer
from src.preprocess import build_text


@pytest.fixture(scope="module")
def quick_articles():
    return load_articles(load_config(overrides=["quick=true"]))


def test_articles_use_part_a_classes_and_numbers(quick_articles):
    with open(ROOT / "results/test/classes.json", encoding="utf-8") as f:
        assert quick_articles.classes == json.load(f)
    frame = quick_articles.frame
    assert (frame.label.map(quick_articles.classes.index) == frame.y).all()
    assert set(frame.split) == {"train", "val", "test"}
    assert frame.row_id.is_unique


def test_quick_keeps_every_class_in_every_split(quick_articles):
    sizes = split_sizes(quick_articles)
    assert (sizes.drop("all") > 0).all().all()
    assert sizes.loc["all", "train"] == pytest.approx(167_196 * 0.01, rel=0.05)


def test_text_is_headline_and_description_as_in_part_a(quick_articles):
    from src.dataset import load_labelled
    full = load_labelled(load_config()).set_index("row_id")
    row = quick_articles.frame.iloc[0]
    src = full.loc[row.row_id]
    assert row.text == build_text(src.headline, src.short_description)


def test_dynamic_padding(tiny_cfg, tiny_articles):
    tokenizer = load_tokenizer(tiny_cfg, tiny_cfg["model"])
    data = encode(tokenizer, tiny_articles.part("train"), max_len=6)
    assert max(len(ids) for ids in data.input_ids) <= 6          # long texts are cut
    loader = make_loader(data, tokenizer, batch_size=4, shuffle=False)
    for batch in loader:
        lengths = batch["attention_mask"].sum(1)
        assert batch["input_ids"].shape[1] == int(lengths.max())  # padded to the longest only
        assert batch["labels"].dtype == torch.long
    first = next(iter(loader))
    assert first["row_ids"].tolist() == tiny_articles.part("train").row_id.tolist()[:4]


def test_shuffle_is_repeatable(tiny_cfg, tiny_articles):
    tokenizer = load_tokenizer(tiny_cfg, tiny_cfg["model"])
    data = encode(tokenizer, tiny_articles.part("train"), max_len=16)
    order = [[b["row_ids"].tolist() for b in make_loader(data, tokenizer, 4, True, seed=7)]
             for _ in range(2)]
    assert order[0] == order[1]


def test_token_lengths(tiny_cfg):
    tokenizer = load_tokenizer(tiny_cfg, tiny_cfg["model"])
    stats = token_lengths(tokenizer, ["politics vote", "travel food recipe movie"], cuts=(4, 6))
    assert stats["max"] == 6 and stats["mean"] == 5.0         # [CLS] ... [SEP] included
    assert stats["<= 4"] == 50.0 and stats["<= 6"] == 100.0


def test_encode_needs_equal_lengths():
    from part_b.src.data import EncodedArticles
    with pytest.raises(ValueError):
        EncodedArticles([[1, 2]], [0, 1], [5])
