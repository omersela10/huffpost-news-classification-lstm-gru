"""Build the submission ZIP: the notebook, the report and the project files it needs.

The full notebook imports our code (src/), reads the data and the split, and loads the
saved runs (results/). So the ZIP holds all of them, taken from git (the committed
versions, never local changes), with the notebook and the report at the top:

    <ids>.zip
        full_project.ipynb        the notebook to run
        <report>.pdf              the report
        README.md, requirements*.txt, src/, configs/, scripts/, tests/,
        data/ (dataset + split), results/ (saved runs and figures)

Usage:
    python scripts/make_submission.py --out 209230879_211564240_316539535.zip
"""

import argparse
import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

# Project files the notebook needs (and the code the examiner grades).
INCLUDE = ["README.md", "requirements.txt", "requirements-lock.txt", "src", "configs",
           "scripts", "tests", "data/news_category_dataset.json", "data/splits",
           "data/categories.md", "results"]


def git_files(ref: str, paths: list[str], cwd: Path) -> dict[str, bytes]:
    """The committed files under `paths` at `ref`, as {path: bytes} (missing paths skipped)."""
    names = subprocess.run(["git", "ls-tree", "-r", "-z", "--name-only", ref, "--", *paths],
                           cwd=cwd, capture_output=True, text=True, check=True).stdout.split("\0")
    names = [n for n in names if n]
    if not names:
        return {}
    tar = subprocess.run(["git", "archive", "--format=tar", ref, "--", *names],
                         cwd=cwd, capture_output=True, check=True).stdout
    files = {}
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        for member in t.getmembers():
            if member.isfile():
                files[member.name] = t.extractfile(member).read()
    return files


def local_changes(paths: list[str], cwd: Path) -> list[str]:
    """Files under `paths` that differ from the last commit (they are not in the ZIP)."""
    out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=cwd,
                         capture_output=True, text=True, check=True).stdout
    return [line[3:] for line in out.splitlines()]


def build(out: Path, notebook: str, report: str, ref: str = "HEAD",
          cwd: Path = Path(".")) -> list[str]:
    """Write the ZIP and return its file names (one notebook only: the full one, on top)."""
    files = git_files(ref, INCLUDE + [notebook, report], cwd)
    for needed in (notebook, report):
        if needed not in files:
            raise FileNotFoundError(f"{needed} is not committed at {ref}")
    top = {notebook: Path(notebook).name, report: Path(report).name}   # moved to the top
    names = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in [notebook, report] + sorted(p for p in files if p not in top):
            if "__pycache__" in path:
                continue
            name = top.get(path, path)
            z.writestr(name, files[path])
            names.append(name)
    return names


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the ZIP to write")
    parser.add_argument("--notebook", default="notebooks/full_project.ipynb")
    parser.add_argument("--report", default="NLP Part 1.pdf")
    parser.add_argument("--ref", default="HEAD", help="git commit to take the files from")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    changed = local_changes(INCLUDE + [args.notebook, args.report], root)
    if changed:
        print("not committed, the ZIP has the committed version of:", *changed, sep="\n  ")
    out = Path(args.out).resolve()
    names = build(out, args.notebook, args.report, args.ref, root)
    print(f"{out.name}: {len(names)} files, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
