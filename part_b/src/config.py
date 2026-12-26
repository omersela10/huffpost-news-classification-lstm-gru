"""Part B settings: part_b/configs/base.yaml, with values changed from the command line.

    cfg = load_config()                                   # the defaults
    cfg = load_config(overrides=["lr=3e-5", "models=[roberta-base]"])   # --set lr=3e-5 "models=[...]"
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "part_b" / "configs" / "base.yaml"


def parse_override(item: str) -> tuple[str, object]:
    """'key=value' -> (key, value), the value read as YAML (numbers, lists, true / false)."""
    key, sep, value = item.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"expected key=value, got {item!r}")
    value = yaml.safe_load(value)
    if isinstance(value, str):
        try:                     # YAML reads "3e-5" (no dot) as text, Python as a number
            value = float(value)
        except ValueError:
            pass
    return key.strip(), value


def load_config(path: Path | str = DEFAULT_CONFIG, overrides: list[str] | None = None) -> dict:
    """The settings of `path`, then the overrides. An unknown key is an error (a typo)."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = parse_override(item)
        if key not in cfg:
            raise KeyError(f"unknown setting {key!r} (settings: {', '.join(sorted(cfg))})")
        cfg[key] = value
    return cfg


def resolve(path: Path | str) -> Path:
    """A path of the config, relative to the repo root (scripts can run from any folder)."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
