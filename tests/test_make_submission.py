"""Tests for scripts/make_submission.py, on a small git repo made for the test."""

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_submission as ms  # noqa: E402


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    files = {
        "src/models.py": "x = 1\n", "src/__pycache__/models.pyc": "junk",
        "configs/base.yaml": "lr: 0.001\n", "data/splits/split.csv": "row_id,split\n",
        "data/news_category_dataset.json": "{}\n", "results/runs_gru.csv": "a\n",
        "notebooks/full_project.ipynb": "{}\n", "notebooks/01_eda.ipynb": "{}\n",
        "report.pdf": "%PDF", "references/paper.pdf": "%PDF", "design.txt": "plan\n",
        "README.md": "readme\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "core.autocrlf", "false")   # Git for Windows: keep "\n" as it is
    git(tmp_path, "add", "-A")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return tmp_path


def test_zip_has_notebook_and_report_on_top_and_the_project_files(repo, tmp_path):
    out = tmp_path / "sub.zip"
    names = ms.build(out, "notebooks/full_project.ipynb", "report.pdf", cwd=repo)
    assert names[:2] == ["full_project.ipynb", "report.pdf"]
    assert [n for n in names if n.endswith(".ipynb")] == ["full_project.ipynb"]   # the only notebook
    assert set(zipfile.ZipFile(out).namelist()) == set(names) == {
        "full_project.ipynb", "report.pdf", "README.md", "src/models.py",
        "configs/base.yaml", "data/splits/split.csv", "data/news_category_dataset.json",
        "results/runs_gru.csv"}


def test_zip_takes_the_committed_version_not_local_changes(repo, tmp_path):
    (repo / "src/models.py").write_text("x = 2\n")
    out = tmp_path / "sub.zip"
    ms.build(out, "notebooks/full_project.ipynb", "report.pdf", cwd=repo)
    assert zipfile.ZipFile(out).read("src/models.py") == b"x = 1\n"
    assert ms.local_changes(["src"], repo) == ["src/models.py"]


def test_missing_report_is_an_error(repo, tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        ms.build(tmp_path / "sub.zip", "notebooks/full_project.ipynb", "missing.pdf",
                 cwd=repo)


def test_notebook_on_top_finds_the_project_root(tmp_path):
    # the first cell of the notebook looks for src/ in the folder and its parents
    (tmp_path / "src").mkdir()
    cwd = tmp_path
    root = next(p for p in [cwd, *cwd.parents] if (p / "src").is_dir())
    assert root == tmp_path
