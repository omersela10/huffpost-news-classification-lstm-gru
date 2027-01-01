"""Size and speed of the final models, measured the same way for every model on one PC.

Speed is model time only: the texts are tokenized and padded into batches before the clock
starts, and tokenization is timed apart. The texts are the first validation articles in a
fixed order (by row id), the same texts for every model and batch size. A batch is padded to
its longest text, so the real and the padded tokens per article are saved too (Part A's
recurrent models skip the padding, the pre-trained models compute it). Each measurement is one pass over all of them, after warm-up passes,
repeated, and the median pass is kept. CPU runs use a fixed number of threads. CPU and GPU
are reported apart and never compared with each other.
    batch 1:  milliseconds per article (one article at a time, as a live service would)
    batch 64: articles per second (many articles at once, as an offline job would)
Part A's LSTM and GRU are measured too, from their checkpoints (with their own NLTK tokens).
File: <results_dir>/benchmark.csv, one row per model, version, device and batch size.
"""

import csv
import platform
import statistics
import time
from datetime import datetime

import pandas as pd
import torch

from part_b.src.runs import results_dir

COLUMNS = ["model", "version", "device", "device_name", "batch_size", "texts",
           "ms_per_article", "articles_per_s", "tokens_per_article",
           "padded_tokens_per_article", "tokenize_ms_per_article", "size_mb",
           "total_params", "threads", "repeats", "quick", "git_commit", "timestamp"]
TEXT_COLUMNS = ["model", "version", "device", "device_name", "git_commit", "timestamp"]


def bench_texts(cfg: dict, n: int) -> list[str]:
    """The first n validation articles by row id (the same texts for every model)."""
    from part_b.src.data import load_articles

    val = load_articles(cfg).part("val").sort_values("row_id")
    return val.text.head(n).tolist()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def median_pass(run, batches: list, device: torch.device, warmup: int, repeats: int) -> float:
    """Median seconds of one pass of `run` over all the batches, after `warmup` passes."""
    times = []
    for i in range(warmup + repeats):
        sync(device)
        start = time.perf_counter()
        for b in batches:
            run(b)
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - start)
    return statistics.median(times)


def chunks(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def token_counts(batches: list, kind: str) -> tuple[int, int]:
    """Real and padded tokens over all the batches."""
    if kind == "rnn":
        return (sum(int(lengths.sum()) for _, lengths in batches),
                sum(ids.numel() for ids, _ in batches))
    return (sum(int(b["attention_mask"].sum()) for b in batches),
            sum(b["input_ids"].numel() for b in batches))


# --- the pre-trained models ---

def transformer_batches(tokenizer, texts: list[str], max_len: int, batch_size: int,
                        device: torch.device) -> list[dict]:
    """Token ids and attention masks, padded per batch (as in the test runs), on the device."""
    out = []
    for part in chunks(texts, batch_size):
        enc = tokenizer(part, truncation=True, max_length=max_len, padding=True,
                        return_tensors="pt")
        out.append({k: enc[k].to(device) for k in ("input_ids", "attention_mask")})
    return out


def tokenize_ms(tokenize, texts: list[str]) -> float:
    """Milliseconds to tokenize one article, one at a time (median of 3 passes)."""
    times = []
    for _ in range(3):
        start = time.perf_counter()
        for t in texts:
            tokenize(t)
        times.append((time.perf_counter() - start) / len(texts) * 1000)
    return statistics.median(times)


def load_transformer(item: dict):
    """The tokenizer and the (compressed) model of a final model, from its run's weights."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from part_b.src.compress import build_variant
    from part_b.src.models import count_parameters
    from part_b.src.runs import run_name, weights_path

    folder = weights_path(item["cfg"])
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"the weights of {run_name(item['cfg'])} are not in {folder}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32)
    total = count_parameters(net)[1]
    return tokenizer, build_variant(net, item["method"], item["level"]).eval(), total


# --- Part A's recurrent models ---

def load_rnn(path):
    """A Part A LSTM or GRU from its checkpoint (config, vocabulary and weights are in it)."""
    from src.models import RNNClassifier

    ck = torch.load(path, map_location="cpu", weights_only=False)
    c, w = ck["config"], ck["model"]
    net = RNNClassifier(len(ck["vocab"]), len(ck["classes"]), c["cell_type"],
                        w["embedding.weight"].shape[1], c["hidden_size"], c["num_layers"],
                        c["bidirectional"], c["dropout"], c["pooling"])
    net.load_state_dict(w)
    return net.eval(), {t: i for i, t in enumerate(ck["vocab"])}, c


def rnn_tokenizer(stoi: dict, c: dict):
    """Text -> Part A token ids (NLTK tokens, cut to max_len, unknown words -> <unk>)."""
    from src.preprocess import preprocess
    from src.vocab import UNK_ID

    def ids(text: str) -> list[int]:
        tokens = preprocess(text, c["lowercase"], c["remove_stopwords"])[:c["max_len"]]
        return [stoi.get(t, UNK_ID) for t in tokens] or [UNK_ID]
    return ids


def rnn_batches(ids: list[list[int]], batch_size: int, device: torch.device) -> list[tuple]:
    from torch.nn.utils.rnn import pad_sequence

    from src.vocab import PAD_ID

    out = []
    for part in chunks(ids, batch_size):
        seqs = [torch.tensor(x) for x in part]
        out.append((pad_sequence(seqs, batch_first=True, padding_value=PAD_ID).to(device),
                    torch.tensor([len(x) for x in part])))
    return out


# --- the plan and the measurements ---

def bench_plan(cfg: dict, runs: pd.DataFrame, final: list[dict]) -> list[dict]:
    """What to measure: Part A's best LSTM and GRU (first seed), the first seed of every
    final pre-trained model and each compressed version. The student with no teacher has
    the student's speed and is left out. FP16 is measured on the GPU only, INT8 on the CPU
    only (its kernels are CPU kernels)."""
    from part_b.src.final import part_a_runs
    from src.config import load_config as part_a_config
    from src.dataset import resolve

    plan = []
    first = part_a_runs()
    for _, r in first.drop_duplicates("network").iterrows():
        plan.append({"model": f"{r.network} (Part A)", "version": "FP32", "kind": "rnn",
                     "path": resolve(part_a_config()["checkpoint_dir"]) / f"{r.run_name}.pt",
                     "devices": ["cpu", "cuda"]})
    seen = set()
    for it in final:
        base = it["group"].split(", ")[0]
        if base == "student with no teacher" or (base, it["method"]) in seen:
            continue
        seen.add((base, it["method"]))
        version = it["group"].split(", ")[1] if ", " in it["group"] else "FP32"
        devices = {"fp16": ["cuda"], "int8": ["cpu"]}.get(it["method"], ["cpu", "cuda"])
        plan.append({"model": base, "version": version, "kind": "transformer", **it,
                     "devices": devices})
    return plan


def measure(item: dict, cfg: dict, device: torch.device, texts: list[str] | None = None,
            log=print) -> list[dict]:
    """Speed rows of one model on one device, one per batch size, all on the same texts. The
    CPU threads are fixed on every device (the GPU runs also use the CPU)."""
    from part_b.src.compress import weights_size_mb
    from part_b.src.runs import git_commit
    from part_b.src.train import free

    torch.set_num_threads(cfg["cpu_threads"])
    texts = texts or bench_texts(cfg, cfg["latency_texts"])
    if item["kind"] == "rnn":
        net, stoi, c = load_rnn(item["path"])
        tokenize = rnn_tokenizer(stoi, c)
        total = sum(p.numel() for p in net.parameters())
        ids = dict(zip(texts, (tokenize(t) for t in texts)))
        make = lambda bs, part: rnn_batches([ids[t] for t in part], bs, device)
        run = lambda b: net(*b)
    else:
        tokenizer, net, total = load_transformer(item)
        tokenize = lambda t: tokenizer(t, truncation=True, max_length=cfg["max_len"])
        make = lambda bs, part: transformer_batches(tokenizer, part, cfg["max_len"], bs, device)
        run = lambda b: net(**b)
    size = weights_size_mb(net)
    net = net.to(device)
    tok_ms = tokenize_ms(tokenize, texts)
    rows = []
    for bs in cfg["latency_batch_sizes"]:
        part = texts
        batches = make(bs, part)
        real, padded = token_counts(batches, item["kind"])
        seconds = median_pass(run, batches, device, cfg["latency_warmup"],
                              cfg["latency_repeats"])
        rows.append({"model": item["model"], "version": item["version"],
                     "device": device.type, "device_name": device_name(device),
                     "batch_size": bs, "texts": len(part),
                     "ms_per_article": round(seconds / len(part) * 1000, 3),
                     "articles_per_s": round(len(part) / seconds, 1),
                     "tokens_per_article": round(real / len(part), 1),
                     "padded_tokens_per_article": round(padded / len(part), 1),
                     "tokenize_ms_per_article": round(tok_ms, 3), "size_mb": round(size, 2),
                     "total_params": total,
                     "threads": torch.get_num_threads(),
                     "repeats": cfg["latency_repeats"], "quick": cfg["quick"],
                     "git_commit": git_commit(),
                     "timestamp": datetime.now().isoformat(timespec="seconds")})
        log(f"{item['model']} {item['version']} on {device.type}, batch {bs}: "
            f"{rows[-1]['ms_per_article']:.2f} ms per article, "
            f"{rows[-1]['articles_per_s']:.0f} articles per second")
    del net
    free(device)
    return rows


def load_benchmark(cfg: dict) -> pd.DataFrame:
    path = results_dir(cfg) / "benchmark.csv"
    if not path.is_file():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, encoding="utf-8", dtype={c: str for c in TEXT_COLUMNS},
                       keep_default_na=False)


def save_rows(cfg: dict, rows: list[dict]) -> None:
    """Add rows to benchmark.csv, replacing older rows of the same model, version, device and
    batch size."""
    path = results_dir(cfg) / "benchmark.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = load_benchmark(cfg)
    new = pd.DataFrame(rows)[COLUMNS]
    key = ["model", "version", "device", "batch_size"]
    if len(old):
        keep = ~old.set_index(key).index.isin(new.set_index(key).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8", lineterminator="\n",
               quoting=csv.QUOTE_MINIMAL)


def is_done(cfg: dict, item: dict, device: str) -> bool:
    b = load_benchmark(cfg)
    return bool(((b.model == item["model"]) & (b.version == item["version"])
                 & (b.device == device)).any())
