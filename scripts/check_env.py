"""M0 environment check: run it on every PC before working on the project.

    python scripts/check_env.py

Checks Python, the packages, the GPU (a real LSTM + GRU training step on it),
the dataset, NLTK data and the embeddings. Prints OK / WARN / FAIL per line and
exits with code 1 if anything FAILs.
"""

import importlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PACKAGES = ["torch", "numpy", "pandas", "sklearn", "matplotlib", "seaborn",
            "nltk", "gensim", "yaml", "tqdm", "jupyter"]
NLTK_RESOURCES = {"punkt_tab": "tokenizers/punkt_tab",
                  "stopwords": "corpora/stopwords"}
failed = False


def report(status: str, what: str, detail: str = "") -> None:
    global failed
    failed |= status == "FAIL"
    print(f"[{status:4}] {what}" + (f": {detail}" if detail else ""))


def check_python() -> None:
    v = sys.version_info
    ok = v >= (3, 11)
    report("OK" if ok else "FAIL", "python", f"{v.major}.{v.minor}.{v.micro}")


def check_packages() -> None:
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            report("OK", name, getattr(mod, "__version__", ""))
        except ImportError as e:
            report("FAIL", name, f"not installed ({e})")


def check_gpu() -> None:
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence

    from src.utils import get_device, set_seed

    if not torch.cuda.is_available():
        report("WARN", "cuda", "no GPU - training will run on CPU (slow)")
    else:
        props = torch.cuda.get_device_properties(0)
        report("OK", "cuda", f"{props.name}, {props.total_memory / 2**30:.1f} GB, "
               f"CUDA {torch.version.cuda}, capability {props.major}.{props.minor}")

    device = get_device()
    set_seed(42)
    # A tiny version of the project's model: embedding -> RNN -> linear,
    # with variable-length (packed) batches, one full training step.
    for cell in (nn.LSTM, nn.GRU):
        try:
            emb = nn.Embedding(1000, 50, padding_idx=0).to(device)
            rnn = cell(50, 64, batch_first=True, bidirectional=True).to(device)
            head = nn.Linear(128, 8).to(device)
            params = [*emb.parameters(), *rnn.parameters(), *head.parameters()]
            opt = torch.optim.Adam(params, lr=1e-3)

            x = torch.randint(1, 1000, (32, 64), device=device)
            lengths = torch.randint(5, 65, (32,))
            y = torch.randint(0, 8, (32,), device=device)

            packed = pack_padded_sequence(emb(x), lengths, batch_first=True,
                                          enforce_sorted=False)
            _, h = rnn(packed)
            h = h[0] if isinstance(h, tuple) else h  # LSTM returns (h, c)
            logits = head(torch.cat([h[-2], h[-1]], dim=1))
            loss = nn.functional.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            report("OK", f"{cell.__name__} train step on {device}",
                   f"loss {loss.item():.3f}")
        except Exception as e:  # noqa: BLE001 - report any failure
            report("FAIL", f"{cell.__name__} train step on {device}", repr(e))


def check_dataset() -> None:
    path = ROOT / "data" / "news_category_dataset.json"
    if not path.exists():
        report("FAIL", "dataset", f"{path} missing")
        return
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    fields = sorted(rows[0])
    report("OK", "dataset", f"{len(rows):,} rows, fields {fields}")


def check_nltk() -> None:
    import nltk
    for name, resource in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
            report("OK", f"nltk {name}")
        except LookupError:
            report("WARN", f"nltk {name}",
                   f"missing - run: python -m nltk.downloader {name}")


def check_embeddings() -> None:
    folder = ROOT / "embeddings"
    expected = {"GloVe 6B": "glove.6B.300d.txt",
                "Word2Vec GoogleNews": "GoogleNews-vectors-negative300.bin"}
    for label, name in expected.items():
        if (folder / name).exists():
            report("OK", label, str(folder / name))
        else:
            report("WARN", label,
                   "missing - run: python scripts/download_embeddings.py")


if __name__ == "__main__":
    check_python()
    check_packages()
    if "torch" in sys.modules or importlib.util.find_spec("torch"):
        check_gpu()
    check_dataset()
    if importlib.util.find_spec("nltk"):
        check_nltk()
    check_embeddings()
    print("\nRESULT:", "FAIL" if failed else "OK (warnings are fine for now)")
    sys.exit(1 if failed else 0)
