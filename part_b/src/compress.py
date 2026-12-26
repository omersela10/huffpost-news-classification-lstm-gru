"""Model compression: INT8 quantization on the CPU (distillation and pruning come later)."""

import copy
import tempfile
import warnings
from pathlib import Path

import torch
from torch import nn


def quantize_int8(model: nn.Module, embeddings: bool = True) -> nn.Module:
    """An INT8 copy of the model, for inference on the CPU only (the input is not changed).

    Post-training dynamic quantization (Lecture 8, slides 12-13): the weights of the linear
    layers are stored in INT8 with one scale per channel, and the activations are quantized
    at run time, so no calibration data is needed. With embeddings=True the word embedding
    table of a Hugging Face model is INT8 too. It is about a third of RoBERTa, and without it
    INT8 is no smaller than FP16. The position and token type tables are tiny and stay FP32.

    PyTorch marks torch.ao.quantization as deprecated. We use it because its replacement
    (torchao 0.18, INT8 weights and activations) ran about 40x slower than FP32 on our CPU.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
        from torch.ao.quantization import (float_qparams_weight_only_qconfig,
                                           per_channel_dynamic_qconfig, quantize_dynamic)
        layers = {nn.Linear: per_channel_dynamic_qconfig}
        if embeddings:
            words = model.get_input_embeddings()
            name = next(n for n, m in model.named_modules() if m is words)
            layers[name] = float_qparams_weight_only_qconfig
        int8 = quantize_dynamic(copy.deepcopy(model).cpu().float().eval(), layers)
    if embeddings:
        # The INT8 table cannot read a sliced batch such as ids[:, :20] (not contiguous).
        int8.get_input_embeddings().register_forward_pre_hook(
            lambda module, inputs: tuple(x.contiguous() for x in inputs))
    return int8


def weights_size_mb(model: nn.Module) -> float:
    """Size of the saved weights file in MB (1 MB = 10^6 bytes)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:   # Windows
        path = Path(folder) / "weights.pt"
        torch.save(model.state_dict(), path)
        return path.stat().st_size / 1e6
