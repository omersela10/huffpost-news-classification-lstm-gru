"""Create the fixed train / validation / test split (run once, commit the file).

    python scripts/make_split.py
    python scripts/make_split.py --data_path data/news_category_dataset.json \
        --out data/splits/split.csv --val_size 0.1 --test_size 0.1 --seed 42
    python scripts/make_split.py --check     # verify the committed file

The split is made on the cleaned data (no empty rows, no duplicate articles),
stratified by the original category and grouped by headline.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import clean_dataset, load_raw, load_split, save_split, split_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_path", type=Path, default=ROOT / "data" / "news_category_dataset.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "splits" / "split.csv")
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true",
                        help="do not write, only verify that --out equals a fresh split")
    args = parser.parse_args()

    df = clean_dataset(load_raw(args.data_path))
    split = split_dataset(df, args.val_size, args.test_size, args.seed)

    if args.check:
        saved = load_split(args.out)
        same = (saved.row_id.tolist() == split.row_id.tolist()
                and saved.split.tolist() == split.split.tolist())
        print(f"{args.out}: {'matches' if same else 'DIFFERS from'} a fresh split")
        sys.exit(0 if same else 1)

    save_split(split, args.out)
    counts = split.split.value_counts().reindex(["train", "val", "test"])
    print(f"wrote {args.out}: {len(split):,} rows")
    for name, n in counts.items():
        print(f"  {name:5} {n:7,}  {100 * n / len(split):5.2f}%")


if __name__ == "__main__":
    main()
