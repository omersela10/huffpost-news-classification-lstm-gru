"""One recurrent classifier for both networks: only cell_type changes (GRU or LSTM)."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

RNNS = {"gru": nn.GRU, "lstm": nn.LSTM}


class RNNClassifier(nn.Module):
    """embedding -> dropout -> GRU / LSTM -> pooling -> dropout -> linear (class scores).

    Padding is skipped with pack_padded_sequence, so a text gets the same output
    alone or in a padded batch.
    pooling: last = final hidden state (both directions when bidirectional),
             mean / max = over the outputs of the real (non-padding) steps.
    """

    def __init__(self, vocab_size: int, num_classes: int, cell_type: str = "gru",
                 embedding_dim: int = 100, hidden_size: int = 128, num_layers: int = 1,
                 bidirectional: bool = True, dropout: float = 0.3, pooling: str = "last",
                 embeddings=None, freeze_embeddings: bool = True, padding_idx: int = 0,
                 frozen_rows=None):
        super().__init__()
        if cell_type not in RNNS:
            raise ValueError(f"cell_type must be one of {list(RNNS)}, got {cell_type!r}")
        if pooling not in ("last", "mean", "max"):
            raise ValueError(f"pooling must be last, mean or max, got {pooling!r}")
        self.cell_type, self.pooling = cell_type, pooling
        self.num_layers, self.directions = num_layers, 2 if bidirectional else 1
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        if embeddings is not None:
            weights = torch.as_tensor(embeddings, dtype=torch.float32)
            if weights.shape != (vocab_size, embedding_dim):
                raise ValueError(f"embeddings shape {tuple(weights.shape)} != "
                                 f"({vocab_size}, {embedding_dim})")
            self.embedding.weight.data.copy_(weights)
        # Embedding training: "trained" (all rows learn), "frozen" (no row learns), or
        # "frozen+oov" (pre-trained rows stay fixed, words without a pre-trained vector learn)
        if not freeze_embeddings:
            self.embedding_mode = "trained"
        elif frozen_rows is None:
            self.embedding_mode = "frozen"
            self.embedding.weight.requires_grad = False
        else:
            self.embedding_mode = "frozen+oov"
            frozen = torch.as_tensor(frozen_rows, dtype=torch.bool).clone()
            if frozen.shape != (vocab_size,):
                raise ValueError(f"frozen_rows must have {vocab_size} entries")
            frozen[padding_idx] = True
            self.register_buffer("frozen_rows", frozen, persistent=False)
        self.dropout = nn.Dropout(dropout)
        self.rnn = RNNS[cell_type](embedding_dim, hidden_size, num_layers=num_layers,
                                   bidirectional=bidirectional, batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size * self.directions, num_classes)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, hidden = self.rnn(packed)
        if self.pooling == "last":
            if self.cell_type == "lstm":
                hidden = hidden[0]                       # (h, c) -> h
            # (layers * directions, B, H) -> last layer, both directions side by side
            last = hidden.view(self.num_layers, self.directions, -1, self.hidden_size)[-1]
            features = torch.cat(list(last), dim=1)
        else:
            out, _ = pad_packed_sequence(out, batch_first=True)        # (B, T_max, H * dirs)
            steps = torch.arange(out.size(1), device=out.device)
            mask = (steps[None, :] < lengths.to(out.device)[:, None]).unsqueeze(-1)
            if self.pooling == "mean":
                features = (out * mask).sum(1) / lengths.to(out.device)[:, None]
            else:
                features = out.masked_fill(~mask, float("-inf")).max(1).values
        return self.fc(self.dropout(features))

    def mask_frozen_grads(self) -> None:
        """Zero the gradients of the pre-trained rows (frozen+oov mode). Call it after
        backward() and before clipping and the optimizer step. An explicit call, not a
        gradient hook, so it also works on a copied or pickled model."""
        weight = self.embedding.weight
        if self.embedding_mode == "frozen+oov" and weight.grad is not None:
            weight.grad.masked_fill_(self.frozen_rows[:, None], 0.0)

    def count_parameters(self, trainable_only: bool = True) -> int:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)
        if trainable_only and self.embedding_mode == "frozen+oov":
            total -= int(self.frozen_rows.sum()) * self.embedding.embedding_dim
        return total
