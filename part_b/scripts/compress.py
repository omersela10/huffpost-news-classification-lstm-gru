"""Compress the trained models and score every version on the validation set: the teacher
in FP16, INT8 and at each pruning level, and the best distilled student in FP16 and INT8,
each with its FP32 original as the reference (part_b/src/compress.py).

    python part_b/scripts/compress.py                    # every version not done yet
    python part_b/scripts/compress.py --methods int8     # some methods only
    python part_b/scripts/compress.py --set quick=true   # the small runs of quick mode
    python part_b/scripts/compress.py --dry-run          # only list the versions

It needs the trained weights of the teacher and the student on this PC. INT8 runs on the CPU,
the others on the GPU when there is one. Versions that are done are skipped, so after a stop
just start it again. A version that fails is reported and the script goes on with the next.
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from part_b.src.compress import METHODS, compression_plan, load_compression, \
    load_or_compress  # noqa: E402
from part_b.src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from part_b.src.train import pick_device  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="change settings")
    p.add_argument("--methods", nargs="*", default=list(METHODS), choices=METHODS)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--retrain", action="store_true", help="build and score again if done")
    p.add_argument("--dry-run", action="store_true", help="list the versions, build nothing")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    device = pick_device(args.device)
    plan = [item for item in compression_plan(cfg) if item["method"] in args.methods]
    done = set(load_compression(cfg).variant)
    failed = []
    for i, item in enumerate(plan, 1):
        name = item["variant"]
        todo = args.retrain or name not in done
        print(f"[{i}/{len(plan)}] {name}: {'to build' if todo else 'done'}", flush=True)
        if args.dry_run or not todo:
            continue
        start = time.perf_counter()
        try:
            load_or_compress(item, retrain=True, device=device,
                             log=lambda m: print("   ", m, flush=True))
            print(f"    done in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
        except Exception:                            # report it, go on with the next one
            traceback.print_exc()
            failed.append(name)
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print("compression finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
