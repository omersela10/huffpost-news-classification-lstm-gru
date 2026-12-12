"""Run settings: defaults from configs/base.yaml, overridden by the command line or a dict."""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "base.yaml"

CHOICES = {
    "cell_type": ("gru", "lstm"),
    "pooling": ("last", "mean", "max"),
    "optimizer": ("adam", "adamw"),
    "lr_scheduler": ("none", "plateau"),
    "device": ("auto", "cpu", "cuda", "mps"),
    "embedding": ("glove-6b-50d", "glove-6b-100d", "glove-6b-200d", "glove-6b-300d",
                  "word2vec-google-news", "own-w2v-300d", "own-w2v-100d", "random"),
}
# Keys whose default is null: the type they take when given.
NULLABLE_TYPES = {"run_name": str}


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("true", "1", "yes", "y"):
        return True
    if str(value).lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected true / false, got {value!r}")


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: dict | None = None) -> dict:
    """Read a YAML config and apply overrides. Unknown keys and bad choices fail."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        base = yaml.safe_load(f)
    cfg = dict(base)
    sources = [overrides or {}]
    if Path(path).resolve() != DEFAULT_CONFIG.resolve():      # a partial config on top of the defaults
        with open(path, encoding="utf-8") as f:
            sources.insert(0, yaml.safe_load(f) or {})
    for source in sources:
        for key, value in source.items():
            if key not in base:
                raise KeyError(f"unknown config key: {key}")
            cfg[key] = coerce(key, value, base[key])
    validate(cfg)
    return cfg


def coerce(key: str, value, default):
    """Give value the type of its default. YAML reads 1e-3 as text, and a notebook
    may pass "false" or 128.0, so every value is converted (or rejected) here."""
    if value is None:
        return None
    try:
        if isinstance(default, bool):
            return str2bool(value)
        if isinstance(default, int):
            number = float(value)
            if not number.is_integer():
                raise ValueError
            return int(number)
        if isinstance(default, float):
            return float(value)
        if default is None:
            return NULLABLE_TYPES.get(key, str)(value)
        return str(value)
    except (ValueError, TypeError, argparse.ArgumentTypeError):
        raise ValueError(f"{key}: cannot use {value!r} (expected {type(default).__name__})") from None


def validate(cfg: dict) -> None:
    for key, allowed in CHOICES.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, got {cfg[key]!r}")
    for key in ("hidden_size", "num_layers", "batch_size", "max_epochs", "max_len",
                "min_freq", "patience", "quick_epochs", "embedding_dim", "lr_patience"):
        if int(cfg[key]) < 1:
            raise ValueError(f"{key} must be at least 1, got {cfg[key]}")
    if not 0 <= cfg["dropout"] < 1:
        raise ValueError(f"dropout must be in [0, 1), got {cfg['dropout']}")
    if not 0 < cfg["quick_fraction"] <= 1:
        raise ValueError(f"quick_fraction must be in (0, 1], got {cfg['quick_fraction']}")
    if cfg["lr"] <= 0:
        raise ValueError(f"lr must be positive, got {cfg['lr']}")
    if not 0 < cfg["lr_factor"] < 1:
        raise ValueError(f"lr_factor must be in (0, 1), got {cfg['lr_factor']}")


def build_parser(defaults: dict | None = None) -> argparse.ArgumentParser:
    """One --option per config key, typed from its default value."""
    defaults = defaults or load_config()
    parser = argparse.ArgumentParser(description="Train one GRU / LSTM classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML file with the defaults (default: configs/base.yaml)")
    for key, value in defaults.items():
        if isinstance(value, bool):
            kind = str2bool
        elif value is None:
            kind = NULLABLE_TYPES.get(key, str)
        else:
            kind = type(value)
        parser.add_argument(f"--{key}", type=kind, default=None, choices=CHOICES.get(key),
                            help=f"default: {value}")
    return parser


def config_from_args(argv=None) -> dict:
    """Parse the command line: --config file first, then every given --option on top."""
    args = vars(build_parser().parse_args(argv))
    path = args.pop("config")
    overrides = {k: v for k, v in args.items() if v is not None}
    return load_config(path, overrides)
