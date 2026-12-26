"""Environment check for Part B: run it on every PC before working on Part B.

    python part_b/scripts/check_env.py
    python part_b/scripts/check_env.py --set "models=[roberta-base]" batch_size=16

The settings come from part_b/configs/base.yaml (--set changes them). For each pre-trained
model it downloads the model (about 0.5 GB each, once), runs real training steps on the GPU
(or a few on the CPU), estimates the time of one epoch, checks that the weights saved in FP16
with the tokenizer load again from the folder with no internet, and that INT8 quantization
works on the CPU: size, speed, and the same output after save and load.
Prints OK / WARN / FAIL per line and exits with code 1 if anything FAILs.
"""

import argparse
import copy
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from part_b.src.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402

failed = False


def report(status: str, what: str, detail: str = "") -> None:
    global failed
    failed |= status == "FAIL"
    print(f"[{status:4}] {what}" + (f": {detail}" if detail else ""), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help='change settings, e.g. --set batch_size=16 "models=[roberta-base]"')
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    return argparse.Namespace(device=args.device, **cfg)


def train_texts(args) -> list[str]:
    """The train articles as model input, in a random order."""
    from src.data import load_raw, load_split
    from src.preprocess import build_text

    df, split = load_raw(resolve(args.data_path)), load_split(resolve(args.split_path))
    df = df[df.row_id.isin(split.row_id[split.split == "train"])]
    df = df.sample(frac=1, random_state=args.seed)
    return [build_text(h, d) for h, d in zip(df.headline, df.short_description)]


def check_training(name, model, tokenizer, texts, args, device) -> None:
    """Real training steps: they must run, fit in memory, and give an epoch time."""
    import torch

    on_gpu = device.type == "cuda"
    steps = args.check_steps_gpu if on_gpu else args.check_steps_cpu
    warmup = args.check_warmup_gpu if on_gpu else 1
    dtype = torch.bfloat16 if on_gpu and torch.cuda.is_bf16_supported() else torch.float16
    if on_gpu:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=on_gpu and dtype == torch.float16)
    labels = torch.randint(0, args.num_labels, (args.batch_size,), device=device)
    for step in range(warmup + steps):
        if step == warmup:                       # the first steps are slower: not timed
            if on_gpu:
                torch.cuda.synchronize()
            start = time.perf_counter()
        first = step * args.batch_size
        batch = tokenizer(texts[first:first + args.batch_size], truncation=True,
                          max_length=args.max_len, padding=True, return_tensors="pt").to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, dtype=dtype, enabled=on_gpu):
            loss = model(**batch, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    if on_gpu:
        torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / steps
    minutes = seconds * len(texts) / args.batch_size / 60
    time_text = f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.0f} hours"
    detail = f"{seconds * 1000:.0f} ms per step, about {time_text} per epoch"
    if on_gpu:
        detail += (f", peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
                   f"{'BF16' if dtype == torch.bfloat16 else 'FP16'}")
    ok = bool(torch.isfinite(loss))
    report("OK" if ok else "FAIL", f"{name} training on {device}",
           detail if ok else f"loss is {loss.item()}")


def check_offline_fp16(name, model, tokenizer, texts, args) -> None:
    """Weights saved in FP16 with the tokenizer, loaded again from the folder only (no internet,
    as on the examiner's PC): the size, and how many predictions change against FP32."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = model.cpu().eval()
    batch = tokenizer(texts[:args.batch_size], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt")
    with torch.inference_mode():
        fp32 = model(**batch).logits
    # ignore_cleanup_errors: on Windows a loaded weights file is memory-mapped and cannot be
    # deleted while the model is alive
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        copy.deepcopy(model).half().save_pretrained(folder)   # the original stays FP32
        tokenizer.save_pretrained(folder)
        size = sum(f.stat().st_size for f in Path(folder).iterdir()) / 1e6
        again = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, dtype=torch.float32).eval()
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        same_ids = torch.equal(tok(texts[:args.batch_size], truncation=True,
                                   max_length=args.max_len, padding=True,
                                   return_tensors="pt")["input_ids"], batch["input_ids"])
        with torch.inference_mode():
            fp16 = again(**batch).logits
        del again                                # frees the file before the folder is removed
    flips = (fp16.argmax(-1) != fp32.argmax(-1)).float().mean().item()
    ok = same_ids and flips == 0
    report("OK" if ok else "WARN", f"{name} FP16 weights + tokenizer, loaded with no internet",
           f"{size:.0f} MB, largest logit change {(fp16 - fp32).abs().max():.4f}, "
           f"{flips:.0%} of {args.batch_size} predictions changed"
           + ("" if same_ids else ", TOKENIZER CHANGED"))


def check_int8(name, model, tokenizer, texts, args) -> None:
    """INT8 on the CPU: size, speed on a batch, and the same output after save and load."""
    import torch
    from transformers import AutoModelForSequenceClassification

    from part_b.src.compress import quantize_int8, weights_size_mb

    model = model.cpu().eval()
    batch = tokenizer(texts[:args.batch_size], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt")

    @torch.inference_mode()
    def batch_ms(m) -> float:
        times = []
        for i in range(args.latency_warmup + args.latency_repeats):
            t = time.perf_counter()
            m(**batch)
            if i >= args.latency_warmup:         # the first passes are warm-up
                times.append((time.perf_counter() - t) * 1000)
        return statistics.median(times)

    int8 = quantize_int8(model)
    with torch.inference_mode():
        before = int8(**batch).logits
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "int8.pt"
        torch.save(int8.state_dict(), path)
        again = quantize_int8(AutoModelForSequenceClassification.from_config(model.config))
        again.load_state_dict(torch.load(path, weights_only=True))
    with torch.inference_mode():
        same = torch.equal(before, again(**batch).logits)
    report("OK" if same else "FAIL", f"{name} INT8 on cpu",
           f"{weights_size_mb(model):.0f} -> {weights_size_mb(int8):.0f} MB, batch of "
           f"{args.batch_size}: {batch_ms(model):.0f} -> {batch_ms(int8):.0f} ms, "
           + ("same output after save and load" if same else "OUTPUT CHANGED after save and load"))


def main() -> int:
    args = parse_args()
    try:
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        report("FAIL", "packages", f"{e} (run: pip install -r part_b/requirements.txt)")
        return 1
    transformers.logging.set_verbosity_error()
    report("OK", "packages", f"torch {torch.__version__}, transformers {transformers.__version__}")

    if args.device == "cuda" and not torch.cuda.is_available():
        report("FAIL", "device", "cuda was asked for, but no CUDA GPU is available")
        return 1
    use_gpu = args.device != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    if use_gpu:
        gpu = torch.cuda.get_device_properties(0)
        report("OK", "device", f"{gpu.name}, {gpu.total_memory / 2**30:.1f} GB")
    else:
        report("WARN", "device", "CPU: fine for inference and INT8, too slow for training")

    torch.set_num_threads(args.cpu_threads)     # fixed, so CPU times are comparable
    report("OK", "cpu threads", str(torch.get_num_threads()))
    texts = train_texts(args)
    report("OK", "train articles", f"{len(texts):,}")
    for name in args.models:
        try:
            torch.manual_seed(args.seed)
            tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(
                name, num_labels=args.num_labels, dtype=torch.float32)
            params = sum(p.numel() for p in model.parameters()) / 1e6
            report("OK", name, f"loaded, {params:.0f} M parameters")
            check_training(name, model, tokenizer, texts, args, device)
            check_offline_fp16(name, model, tokenizer, texts, args)
            check_int8(name, model, tokenizer, texts, args)
        except Exception as e:  # noqa: BLE001 - report any failure and go on to the next model
            report("FAIL", name, repr(e))
    print("\nRESULT:", "FAIL" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
