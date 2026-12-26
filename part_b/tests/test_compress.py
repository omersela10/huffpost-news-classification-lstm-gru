"""part_b/src/compress.py on a tiny random BERT (nothing is downloaded)."""

import pytest
import torch

transformers = pytest.importorskip("transformers", reason="Part B packages not installed")

from part_b.src.compress import quantize_int8, weights_size_mb  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    cfg = transformers.BertConfig(vocab_size=500, hidden_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, intermediate_size=128, num_labels=8)
    return transformers.BertForSequenceClassification(cfg).eval()


@pytest.fixture
def batch():
    ids = torch.randint(1, 500, (4, 12), generator=torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0                              # one shorter text, padded
    return {"input_ids": ids, "attention_mask": mask}


@torch.inference_mode()
def logits(model, batch):
    return model(**batch).logits


@pytest.mark.parametrize("embeddings", [True, False])
def test_int8_output_is_close_and_model_unchanged(model, batch, embeddings):
    before = logits(model, batch)
    int8 = quantize_int8(model, embeddings)
    assert torch.allclose(logits(int8, batch), before, atol=0.1)
    assert torch.equal(logits(model, batch), before)      # the original is not touched
    assert next(model.parameters()).dtype == torch.float32


def test_int8_is_smaller_and_embeddings_matter(model):
    full = weights_size_mb(model)
    linear_only = weights_size_mb(quantize_int8(model, embeddings=False))
    both = weights_size_mb(quantize_int8(model))
    assert both < linear_only < full


def test_int8_accepts_a_model_in_training_mode(model, batch):
    model.train()
    int8 = quantize_int8(model)
    assert not int8.training and model.training
    assert torch.equal(logits(int8, batch), logits(int8, batch))      # no dropout


def test_int8_save_and_load_gives_the_same_output(model, batch, tmp_path):
    int8 = quantize_int8(model)
    torch.save(int8.state_dict(), tmp_path / "int8.pt")
    again = quantize_int8(transformers.BertForSequenceClassification(model.config))
    again.load_state_dict(torch.load(tmp_path / "int8.pt", weights_only=True))
    assert torch.equal(logits(again, batch), logits(int8, batch))


def test_int8_works_with_and_without_token_types_and_on_a_sliced_batch(model, batch):
    int8 = quantize_int8(model)
    plain = logits(int8, batch)                           # BERT fills in token_type_ids itself
    with_types = {**batch, "token_type_ids": torch.zeros_like(batch["input_ids"])}
    assert torch.allclose(logits(int8, with_types), plain, atol=1e-5)
    sliced = {k: v[:, :6] for k, v in batch.items()}
    assert torch.allclose(logits(int8, sliced), logits(model, sliced), atol=0.1)


def test_int8_word_table_is_quantized_for_real(model):
    int8 = quantize_int8(model)
    assert int8.get_input_embeddings().weight().is_quantized
    assert int8.classifier.weight().dtype == torch.qint8


ENGINES = [e for e in ("x86", "fbgemm", "qnnpack") if e in torch.backends.quantized.supported_engines]


@pytest.mark.parametrize("engine", ENGINES)
def test_int8_runs_on_every_quantization_engine(model, batch, engine):
    # x86 / fbgemm: Intel and AMD CPUs (Windows, Linux, Intel Mac). qnnpack: ARM CPUs
    # (Apple Silicon Mac). The examiner's PC can be any of them.
    old = torch.backends.quantized.engine
    torch.backends.quantized.engine = engine
    try:
        int8 = quantize_int8(model)
        assert torch.allclose(logits(int8, batch), logits(model, batch), atol=0.1)
    finally:
        torch.backends.quantized.engine = old
