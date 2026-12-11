"""Train one GRU / LSTM classifier. Every setting in configs/base.yaml is an option.

    python scripts/run_experiment.py                                   # defaults (GRU)
    python scripts/run_experiment.py --cell_type lstm --hidden_size 256 --lr 0.0005
    python scripts/run_experiment.py --quick true                       # a few minutes on CPU
    python scripts/run_experiment.py --config configs/my_run.yaml --seed 1

Each run adds one row to results/runs_<cell_type>.csv and saves its learning
curve in results/history/ and its best model in checkpoints/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config_from_args  # noqa: E402
from src.train import train  # noqa: E402


def main(argv=None) -> None:
    train(config_from_args(argv))


if __name__ == "__main__":
    main()
