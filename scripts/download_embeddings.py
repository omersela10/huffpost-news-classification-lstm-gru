"""Download pre-trained word embeddings into embeddings/ (git-ignored).

Usage:
    python scripts/download_embeddings.py                    # GloVe 6B only
    python scripts/download_embeddings.py --names glove-6b word2vec-google-news
    python scripts/download_embeddings.py --out /data/embeddings

Files that already exist are skipped, so the script is safe to re-run.
"""

import argparse
import gzip
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

SOURCES = {
    # Stanford GloVe, 400k lowercase words, 50/100/200/300 dims (~822 MB zip).
    "glove-6b": {
        "urls": [
            "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip",
            "https://nlp.stanford.edu/data/glove.6B.zip",
            "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
        ],
        "file": "glove.6B.zip",
        "extract": "zip",
    },
    # Google News Word2Vec, 3M cased words/phrases, 300 dims (~1.6 GB gz),
    # mirrored by the gensim-data project.
    "word2vec-google-news": {
        "urls": [
            "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
            "word2vec-google-news-300/word2vec-google-news-300.gz",
        ],
        "file": "GoogleNews-vectors-negative300.bin.gz",
        "extract": "gz",
    },
}


def download(url: str, dest: Path) -> None:
    """Download url to dest with a progress bar (via a .part file)."""
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def download_any(urls: list[str], dest: Path) -> None:
    """Try each mirror in order until one works."""
    for url in urls:
        try:
            print(f"downloading {url}")
            download(url, dest)
            return
        except OSError as e:  # URLError, connection reset, disk errors
            print(f"  failed: {e}")
    raise SystemExit(f"all mirrors failed for {dest.name}")


def extract(archive: Path, kind: str, out_dir: Path) -> None:
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if not (out_dir / member).exists():
                    print(f"extracting {member}")
                    zf.extract(member, out_dir)
    elif kind == "gz":
        target = out_dir / archive.name.removesuffix(".gz")
        if not target.exists():
            print(f"extracting {target.name}")
            with gzip.open(archive, "rb") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--names", nargs="+", default=["glove-6b"],
                        choices=sorted(SOURCES), help="embeddings to download")
    parser.add_argument("--out", type=Path, default=Path("embeddings"),
                        help="output folder (default: embeddings/)")
    parser.add_argument("--no-extract", action="store_true",
                        help="keep the archives only")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        src = SOURCES[name]
        archive = args.out / src["file"]
        if archive.exists():
            print(f"{archive} exists, skipping download")
        else:
            download_any(src["urls"], archive)
        if not args.no_extract:
            extract(archive, src["extract"], args.out)


if __name__ == "__main__":
    main()
