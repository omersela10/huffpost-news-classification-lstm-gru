"""Run the fine-tuning and distillation sweep: learning rates, head only, more seeds of the
best, then the student with and without the teacher (part_b/src/sweep.py lists the stages).

    python part_b/scripts/sweep.py                       # everything
    python part_b/scripts/sweep.py --stages student_lr distill student_seeds   # the student
    python part_b/scripts/sweep.py --stages lr head      # some stages only
    python part_b/scripts/sweep.py --set quick=true      # every run small, a few minutes
    python part_b/scripts/sweep.py --dry-run             # only list the runs

Runs that are already done are skipped, so after a stop just start it again.
When a model's best learning rate is at the edge of `lrs`, the next one beyond it
(`lrs_lower`, `lrs_higher`) is trained too, while it keeps improving.
A run that fails is reported and the sweep goes on with the next one.
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from part_b.src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from part_b.src.runs import load_or_train, load_runs, run_name  # noqa: E402
from part_b.src.sweep import KD_STAGES, STAGES, stage_runs  # noqa: E402
from part_b.src.train import pick_device  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="change settings")
    p.add_argument("--stages", nargs="*", default=list(STAGES + KD_STAGES),
                   choices=STAGES + KD_STAGES)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dry-run", action="store_true", help="list the runs, train nothing")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    device = pick_device(args.device)
    failed = []
    for stage in args.stages:
        seen = set()                 # the learning-rate stage can add runs after its runs end
        while True:
            try:
                plan = stage_runs(cfg, stage)
            except ValueError as e:                  # the learning-rate runs are not all done
                print(f"[{stage}] {'later' if args.dry_run else 'skipped'}: {e}", flush=True)
                if not args.dry_run:
                    failed.append(f"{stage} (waits for the learning-rate runs)")
                break
            new = [r for r in plan if run_name(r) not in seen]
            if not new:
                break
            done = set(load_runs(cfg).run_name)
            for i, run in enumerate(plan, 1):
                name = run_name(run)
                if name in seen:
                    continue
                seen.add(name)
                status = "done" if name in done else "to train"
                print(f"[{stage} {i}/{len(plan)}] {name}: {status}", flush=True)
                if args.dry_run or name in done:
                    continue
                start = time.perf_counter()
                try:
                    row = load_or_train(run, device=device,
                                        log=lambda m: print("   ", m, flush=True))
                    print(f"    done in {(time.perf_counter() - start) / 60:.0f} min, "
                          f"val macro-F1 {row['val_macro_f1']:.4f}", flush=True)
                except Exception:                    # report it, go on with the next run
                    traceback.print_exc()
                    failed.append(name)
            if args.dry_run:
                break
    if failed:
        print(f"FAILED runs: {', '.join(failed)}")
        return 1
    print("sweep finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
