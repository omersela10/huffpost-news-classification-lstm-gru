"""scripts/download_embeddings.py on small fake archives (no network)."""

import gzip
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_embeddings.py"
spec = importlib.util.spec_from_file_location("download_embeddings", SCRIPT)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)

GLOVE_FILES = [f"glove.6B.{d}d.txt" for d in (50, 100, 200, 300)]


@pytest.fixture
def out(tmp_path, monkeypatch):
    """A folder that already holds both archives; downloading is forbidden."""
    with zipfile.ZipFile(tmp_path / "glove.6B.zip", "w") as zf:
        for name in GLOVE_FILES:
            zf.writestr(name, "the 0.1 0.2\n")
    with gzip.open(tmp_path / "GoogleNews-vectors-negative300.bin.gz", "wb") as f:
        f.write(b"fake word2vec")

    def no_download(urls, dest):
        raise AssertionError(f"tried to download {dest.name}")

    monkeypatch.setattr(dl, "download_any", no_download)
    return tmp_path


def run(monkeypatch, out, *args):
    monkeypatch.setattr(sys, "argv", ["download_embeddings.py", "--out", str(out),
                                      "--names", "glove-6b", "word2vec-google-news", *args])
    dl.main()


def test_extract_keeps_archives_by_default(monkeypatch, out):
    run(monkeypatch, out)
    for name in GLOVE_FILES:
        assert (out / name).read_text() == "the 0.1 0.2\n"
    assert (out / "GoogleNews-vectors-negative300.bin").read_bytes() == b"fake word2vec"
    assert (out / "glove.6B.zip").exists()
    assert not list(out.glob("*.part"))


def test_delete_archives_then_rerun_does_not_download(monkeypatch, out):
    run(monkeypatch, out, "--delete-archives")
    assert not (out / "glove.6B.zip").exists()
    assert not (out / "GoogleNews-vectors-negative300.bin.gz").exists()
    assert all((out / name).exists() for name in GLOVE_FILES)
    run(monkeypatch, out, "--delete-archives")  # no_download would raise


def test_leftover_part_file_is_not_treated_as_extracted(monkeypatch, out):
    # An interrupted extraction leaves only a .part file, never the final name.
    (out / "GoogleNews-vectors-negative300.bin.part").write_bytes(b"half")
    run(monkeypatch, out, "--delete-archives")
    assert (out / "GoogleNews-vectors-negative300.bin").read_bytes() == b"fake word2vec"


def test_zip_member_cannot_escape_the_output_folder(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as zf:
        zf.writestr("../outside.txt", "x")
        zf.writestr("folder/", "")                 # directory entry: skipped
    dl.extract(tmp_path / "evil.zip", "zip", out)
    assert not (tmp_path / "outside.txt").exists()
    assert (out / "outside.txt").read_text() == "x"
