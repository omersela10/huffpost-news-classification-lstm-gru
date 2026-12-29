"""Fine-tune one pre-trained model (one run) and save its weights and scores.

    python part_b/scripts/train.py                                   # BERT, the base settings
    python part_b/scripts/train.py --set model=roberta-base lr=3e-5 seed=1
    python part_b/scripts/train.py --set quick=true                  # a small run, minutes
    python part_b/scripts/train.py --set head_only=true --retrain

Settings come from part_b/configs/base.yaml (--set changes them). A run that is already in
part_b/results/runs.csv is not trained again unless --retrain is given.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from part_b.src.config import DEFAULT_CONFIG, load_config  # noqa: E402
from part_b.src.runs import load_or_train, run_name  # noqa: E402
from part_b.src.train import pick_device  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help='change settings, e.g. --set lr=3e-5 "model=roberta-base"')
    p.add_argument("--retrain", action="store_true", help="train even if the run exists")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    row = load_or_train(cfg, args.retrain, pick_device(args.device))
    print(f"{run_name(cfg)}: val macro-F1 {row['val_macro_f1']:.4f}, "
          f"accuracy {row['val_accuracy']:.4f}, best epoch {row['best_epoch']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
