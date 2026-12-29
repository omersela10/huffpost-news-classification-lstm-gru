"""Combine the stage notebooks into the one submission notebook.

    python part_b/scripts/merge_notebooks.py          # writes part_b/notebooks/part_b.ipynb

The stage notebooks are part_b/notebooks/NN_*.ipynb, in the order of their numbers. Every one
starts with the same setup cell (its first code cell): the merged notebook has it once, and the
script stops with an error if one notebook has a different setup cell. Outputs are removed:
run the merged notebook once, top to bottom, to fill them in.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = ROOT / "part_b" / "notebooks"
OUTPUT = "part_b.ipynb"
TITLE = ("# HuffPost news classification, Part B: pre-trained models and model compression\n"
         "\n"
         "Set `QUICK = False` in the first cell for the full data. With `QUICK = True` every part "
         "runs on a small share of the data, on any PC.")


def source(cell: dict) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def stage_notebooks(folder: Path) -> list[Path]:
    """NN_name.ipynb files in the order of NN (the merged notebook itself is not one).
    Two notebooks with the same number are an error, so the order is the same on any OS."""
    found = sorted((p for p in folder.glob("*.ipynb") if re.match(r"\d+_", p.name)),
                   key=lambda p: (int(p.name.split("_")[0]), p.name))
    numbers = [int(p.name.split("_")[0]) for p in found]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"two stage notebooks have the same number: {[p.name for p in found]}")
    return found


def setup_index(cells: list[dict], name: str) -> int:
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            return i
    raise ValueError(f"{name} has no code cell, so no setup cell")


def clean(cell: dict) -> dict:
    """The cell without outputs, run counts and editor metadata."""
    out = {"cell_type": cell["cell_type"], "id": "", "metadata": {}, "source": source(cell)}
    if cell["cell_type"] == "code":
        out.update(execution_count=None, outputs=[])
    if cell.get("attachments"):
        out["attachments"] = cell["attachments"]
    return out


def merge(paths: list[Path]) -> dict:
    if not paths:
        raise ValueError("no stage notebooks (NN_name.ipynb) to merge")
    setup, cells, metadata = None, [], None
    for path in paths:
        nb = json.loads(path.read_text(encoding="utf-8"))
        nb_cells = nb["cells"]
        i = setup_index(nb_cells, path.name)
        if setup is None:
            setup, metadata = source(nb_cells[i]), nb.get("metadata", {})
        elif source(nb_cells[i]).strip() != setup.strip():
            raise ValueError(f"{path.name}: its setup cell differs from {paths[0].name}'s. "
                             "Every stage notebook must start with the same setup cell.")
        cells += [clean(c) for j, c in enumerate(nb_cells) if j != i]
    head = [clean({"cell_type": "markdown", "source": TITLE}),
            clean({"cell_type": "code", "source": setup})]
    cells = head + cells
    for n, cell in enumerate(cells, 1):       # nbformat 4.5 needs a unique id in every cell
        cell["id"] = f"cell-{n}"
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folder", type=Path, default=NOTEBOOKS, help="folder of stage notebooks")
    p.add_argument("--output", type=Path, default=None, help=f"default: <folder>/{OUTPUT}")
    args = p.parse_args(argv)
    paths = stage_notebooks(args.folder)
    nb = merge(paths)
    out = args.output or args.folder / OUTPUT
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{out}: {len(nb['cells'])} cells from {', '.join(p.name for p in paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
