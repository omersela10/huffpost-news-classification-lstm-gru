"""Small shared helpers: seeding, device selection, timing."""

import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (CPU + all GPUs).

    deterministic=True also makes cuDNN deterministic: slower, but runs repeat
    exactly. Use it for the final runs (design section 3).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(prefer: str = "cuda") -> torch.device:
    """Return the GPU if available (and preferred), otherwise the CPU."""
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@contextmanager
def timer(name: str = "block"):
    """Print the wall time of a code block: `with timer("epoch"): ...`."""
    start = time.perf_counter()
    yield
    print(f"[{name}] {time.perf_counter() - start:.2f}s")
