"""src/models.py: shapes, padding, embeddings."""

import numpy as np
import pytest
import torch

from src.models import RNNClassifier


def batch(lengths, vocab=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(len(lengths), max(lengths), dtype=torch.long)
    for i, n in enumerate(lengths):
        ids[i, :n] = torch.randint(2, vocab, (n,), generator=g)
    return ids, torch.tensor(lengths)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
@pytest.mark.parametrize("pooling", ["last", "mean", "max"])
@pytest.mark.parametrize("bidirectional, layers", [(True, 1), (False, 2), (True, 2)])
def test_output_shape(cell, pooling, bidirectional, layers):
    model = RNNClassifier(50, 8, cell, 16, 12, layers, bidirectional, 0.1, pooling)
    ids, lengths = batch([5, 3, 7, 1])
    assert model(ids, lengths).shape == (4, 8)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
@pytest.mark.parametrize("pooling", ["last", "mean", "max"])
def test_padding_does_not_change_the_output(cell, pooling):
    """A text alone and the same text inside a longer padded batch give the same scores."""
    torch.manual_seed(0)
    model = RNNClassifier(50, 8, cell, 16, 12, 2, True, 0.3, pooling).eval()
    ids, lengths = batch([3, 9, 6])
    together = model(ids, lengths)
    for i, n in enumerate(lengths.tolist()):
        alone = model(ids[i:i + 1, :n], lengths[i:i + 1])
        assert torch.allclose(alone, together[i:i + 1], atol=1e-5)


def test_last_pooling_uses_both_directions():
    """With last pooling the backward direction sees the whole text: changing the first
    word must change the output even though the forward state is read at the end."""
    torch.manual_seed(0)
    model = RNNClassifier(50, 8, "gru", 16, 12, 1, True, 0.0, "last").eval()
    ids, lengths = batch([6])
    changed = ids.clone()
    changed[0, 0] = (ids[0, 0] + 1) % 48 + 2
    assert not torch.allclose(model(ids, lengths), model(changed, lengths))


def test_pretrained_embeddings_frozen_or_trainable():
    weights = np.random.default_rng(0).normal(size=(50, 16)).astype(np.float32)
    frozen = RNNClassifier(50, 8, embedding_dim=16, embeddings=weights, freeze_embeddings=True)
    assert torch.equal(frozen.embedding.weight, torch.from_numpy(weights))
    assert not frozen.embedding.weight.requires_grad
    trainable = RNNClassifier(50, 8, embedding_dim=16, embeddings=weights, freeze_embeddings=False)
    assert trainable.embedding.weight.requires_grad
    assert frozen.count_parameters() == trainable.count_parameters() - 50 * 16


def test_bad_arguments():
    with pytest.raises(ValueError):
        RNNClassifier(50, 8, "rnn")
    with pytest.raises(ValueError):
        RNNClassifier(50, 8, pooling="sum")
    with pytest.raises(ValueError):
        RNNClassifier(50, 8, embedding_dim=16, embeddings=np.zeros((49, 16)))


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_can_learn_a_small_batch(cell):
    """The classic check that gradients flow: 32 random texts are learned perfectly."""
    torch.manual_seed(0)
    model = RNNClassifier(50, 4, cell, 16, 32, 1, True, 0.0, "last", freeze_embeddings=False)
    ids, lengths = batch([4 + i % 6 for i in range(32)])
    y = torch.arange(32) % 4
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(ids, lengths), y)
        loss.backward()
        opt.step()
    assert (model(ids, lengths).argmax(1) == y).all()


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_last_pooling_reads_the_top_layer(cell):
    """Reference from the padded outputs of the top layer: forward state at the last real
    step, backward state at step 0. Catches a wrong layer or direction index."""
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    torch.manual_seed(0)
    model = RNNClassifier(50, 8, cell, 16, 12, 3, True, 0.0, "last").eval()
    ids, lengths = batch([9, 3, 5, 1])
    packed = pack_padded_sequence(model.embedding(ids), lengths, batch_first=True, enforce_sorted=False)
    out, _ = pad_packed_sequence(model.rnn(packed)[0], batch_first=True)
    forward, backward = out[torch.arange(4), lengths - 1, :12], out[:, 0, 12:]
    assert torch.allclose(model.fc(torch.cat([forward, backward], 1)), model(ids, lengths), atol=1e-6)
