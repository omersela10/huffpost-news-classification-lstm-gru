"""Measure the size and speed of every final model on this PC (part_b/src/benchmark.py).

    python part_b/scripts/benchmark.py                 # every model and device not measured yet
    python part_b/scripts/benchmark.py --devices cpu   # the CPU only
    python part_b/scripts/benchmark.py --dry-run       # only list what would be measured

Run it with nothing else busy on the PC and, on a laptop, with the charger in: the times are
only comparable when they are measured under the same conditions. It needs the trained
weights of the final models and Part A's checkpoints. Models already measured are skipped,
use --retrain to measure them all again (best done in one go, for the same conditions).
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from part_b.src.benchmark import bench_plan, bench_texts, is_done, measure, save_rows  # noqa: E402
from part_b.src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from part_b.src.final import final_models  # noqa: E402
from part_b.src.runs import load_runs  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="change settings")
    p.add_argument("--devices", nargs="*", default=["cpu", "cuda"], choices=("cpu", "cuda"))
    p.add_argument("--retrain", action="store_true", help="measure again if done")
    p.add_argument("--dry-run", action="store_true", help="list the measurements, run nothing")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    runs = load_runs(cfg)
    plan = bench_plan(cfg, runs, final_models(cfg, runs))
    devices = [d for d in args.devices if d == "cpu" or torch.cuda.is_available()]
    todo = [(it, d) for d in devices for it in plan if d in it["devices"]]
    texts = None if args.dry_run else bench_texts(cfg, cfg["latency_texts"])
    failed = []
    for i, (item, dev) in enumerate(todo, 1):
        label = f"{item['model']}, {item['version']} on {dev}"
        go = args.retrain or not is_done(cfg, item, dev)
        print(f"[{i}/{len(todo)}] {label}: {'to measure' if go else 'done'}", flush=True)
        if args.dry_run or not go:
            continue
        start = time.perf_counter()
        try:
            rows = measure(item, cfg, torch.device(dev), texts,
                           log=lambda m: print("   ", m, flush=True))
            save_rows(cfg, rows)
            print(f"    done in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
        except Exception:                            # report it, go on with the next one
            traceback.print_exc()
            failed.append(label)
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print("benchmark finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
