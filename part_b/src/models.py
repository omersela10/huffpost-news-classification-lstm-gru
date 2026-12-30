"""Pre-trained models: the tokenizer and a model with an 8-class head.

The head reads the first token (CLS for BERT, <s> for RoBERTa), the standard way to classify
with these models (Lecture 5, slide 12), as Hugging Face's ...ForSequenceClassification does:
a dense layer with tanh, then the output layer. For BERT the dense layer is its pre-trained
"pooler", for RoBERTa a new one.
"""

import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from part_b.src.config import resolve


# The two main models get short run names. Any other model keeps its full name, so two
# different models never share a run name.
SHORT_NAMES = {"bert-base-uncased": "bert", "roberta-base": "roberta"}


def short_name(model: str) -> str:
    """'bert-base-uncased' -> 'bert', 'roberta-base' -> 'roberta', 'org/x-y' -> 'org-x-y',
    a local folder -> its folder name (on any OS)."""
    if model in SHORT_NAMES:
        return SHORT_NAMES[model]
    if Path(model).is_dir() or "\\" in model:
        return re.split(r"[\\/]", model.rstrip("/\\"))[-1]
    return model.replace("/", "-")


def tokenizer_dir(cfg: dict, model: str) -> Path:
    """Local copy of a Hugging Face model's tokenizer ('org/name' -> 'org__name')."""
    return resolve(cfg["weights_dir"]) / "tokenizers" / model.replace("/", "__")


def load_tokenizer(cfg: dict, model: str):
    """The tokenizer, from its local copy (part_b/weights/tokenizers/) when there is one,
    else downloaded once and copied there, so that later runs need no internet."""
    if Path(model).is_dir():                     # a saved model folder: it has its tokenizer
        return AutoTokenizer.from_pretrained(model, local_files_only=True)
    local = tokenizer_dir(cfg, model)
    if (local / "tokenizer_config.json").is_file():
        return AutoTokenizer.from_pretrained(local, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.save_pretrained(local)
    return tokenizer


def keep_layers(n: int, k: int) -> list[int]:
    """k evenly spaced layers out of n, the first one included: 12 -> 6 gives 0, 2, 4 ... 10."""
    if not 0 < k <= n:
        raise ValueError(f"cannot keep {k} of {n} layers")
    return [i * n // k for i in range(k)]


def build_model(model: str, num_labels: int, dropout: float, head_only: bool = False,
                layers: int = 0, **kwargs):
    """A pre-trained encoder with a new classification head (random start).

    head_only: the encoder is frozen and only the head is trained: model.classifier, and for
    BERT also its pooler, so that both models train a hidden layer and an output layer.
    layers: a smaller student made from that many evenly spaced layers of the pre-trained
    encoder (as DistilBERT was, Lecture 8), with the same embeddings. 0 keeps all layers.
    kwargs go to from_pretrained (e.g. local_files_only=True, dtype).
    """
    net = AutoModelForSequenceClassification.from_pretrained(
        model, num_labels=num_labels, classifier_dropout=dropout, **kwargs)
    if layers:
        encoder = net.base_model.encoder
        keep = keep_layers(len(encoder.layer), layers)
        encoder.layer = torch.nn.ModuleList(encoder.layer[i] for i in keep)
        net.config.num_hidden_layers = layers      # saved with the weights, so it loads back
    if head_only:
        for name, p in net.base_model.named_parameters():
            p.requires_grad = name.startswith("pooler.")
    return net


def count_parameters(net) -> tuple[int, int]:
    """(trainable, total) parameters."""
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return trainable, total
