"""Score every final model on the test part, once (part_b/src/final.py).

    python part_b/scripts/final_test.py                    # every model not scored yet
    python part_b/scripts/final_test.py --set quick=true   # the small runs of quick mode
    python part_b/scripts/final_test.py --dry-run          # only list the models

The models were chosen on validation before this runs. It needs their trained weights on this
PC. INT8 runs on the CPU, the others on the GPU when there is one. Models already scored are
skipped, so after a stop just start it again. A model that fails is reported and the script
goes on with the next.
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from part_b.src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from part_b.src.final import final_models, load_or_test, test_path  # noqa: E402
from part_b.src.runs import load_runs  # noqa: E402
from part_b.src.train import pick_device  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="change settings")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--retrain", action="store_true", help="score again if done")
    p.add_argument("--dry-run", action="store_true", help="list the models, score nothing")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    device = pick_device(args.device)
    items = final_models(cfg, load_runs(cfg))
    failed = []
    for i, item in enumerate(items, 1):
        todo = args.retrain or not test_path(cfg, item["name"]).is_file()
        print(f"[{i}/{len(items)}] {item['name']}: {'to score' if todo else 'done'}", flush=True)
        if args.dry_run or not todo:
            continue
        start = time.perf_counter()
        try:
            load_or_test(item, retrain=True, device=device,
                         log=lambda m: print("   ", m, flush=True))
            print(f"    done in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
        except Exception:                            # report it, go on with the next one
            traceback.print_exc()
            failed.append(item["name"])
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print("test scoring finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
