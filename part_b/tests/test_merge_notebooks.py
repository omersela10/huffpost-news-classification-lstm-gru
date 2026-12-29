"""part_b/scripts/merge_notebooks.py: the stage notebooks -> one notebook."""

import json
import sys

import pytest

from part_b.src.config import ROOT

sys.path.insert(0, str(ROOT / "part_b" / "scripts"))
import merge_notebooks as mn  # noqa: E402

SETUP = "import sys\nQUICK = True\n"


def write_nb(path, cells):
    nb = {"cells": [{"cell_type": t, "metadata": {"x": 1}, "source": s,
                     **({"execution_count": 3, "outputs": [{"output_type": "stream",
                                                            "name": "stdout", "text": "hi"}]}
                        if t == "code" else {})}
                    for t, s in cells],
          "metadata": {"kernelspec": {"name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb), encoding="utf-8")


def test_merge_keeps_one_setup_cell_in_number_order(tmp_path):
    write_nb(tmp_path / "10_last.ipynb", [("markdown", "# Part 10"), ("code", SETUP),
                                          ("code", "c = 3")])
    write_nb(tmp_path / "01_data.ipynb", [("markdown", "# Part 1"), ("code", SETUP),
                                          ("code", "a = 1")])
    write_nb(tmp_path / "02_fit.ipynb", [("code", [SETUP]), ("code", "b = 2")])
    write_nb(tmp_path / "part_b.ipynb", [("code", "old")])          # not a stage notebook
    write_nb(tmp_path / "notes.ipynb", [("code", "scratch")])       # not a stage notebook
    assert mn.main(["--folder", str(tmp_path)]) == 0
    nb = json.loads((tmp_path / "part_b.ipynb").read_text(encoding="utf-8"))
    sources = [mn.source(c) for c in nb["cells"]]
    assert sources[1] == SETUP and sources.count(SETUP) == 1
    assert sources[2:] == ["# Part 1", "a = 1", "b = 2", "# Part 10", "c = 3"]
    assert all(c.get("outputs", []) == [] and c["metadata"] == {} for c in nb["cells"])
    assert nb["metadata"]["kernelspec"]["name"] == "python3"


def test_a_different_setup_cell_stops_the_merge(tmp_path):
    write_nb(tmp_path / "01_a.ipynb", [("code", SETUP)])
    write_nb(tmp_path / "02_b.ipynb", [("code", SETUP + "RETRAIN = True\n")])
    with pytest.raises(ValueError, match="02_b.ipynb"):
        mn.merge(mn.stage_notebooks(tmp_path))


def test_no_notebooks_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        mn.merge(mn.stage_notebooks(tmp_path))


def test_two_notebooks_with_one_number_is_an_error(tmp_path):
    write_nb(tmp_path / "02_a.ipynb", [("code", SETUP)])
    write_nb(tmp_path / "2_b.ipynb", [("code", SETUP)])
    with pytest.raises(ValueError, match="same number"):
        mn.stage_notebooks(tmp_path)


def test_the_merged_notebook_is_valid_and_up_to_date():
    nbformat = pytest.importorskip("nbformat")
    paths = mn.stage_notebooks(mn.NOTEBOOKS)
    assert paths, "part_b/notebooks has no stage notebook"
    nb = mn.merge(paths)
    assert "QUICK" in mn.source(nb["cells"][1])
    nbformat.validate(nbformat.from_dict(nb))                 # ids included (nbformat 4.5)
    committed = json.loads((mn.NOTEBOOKS / mn.OUTPUT).read_text(encoding="utf-8"))
    assert committed == nb, "run python part_b/scripts/merge_notebooks.py and commit the result"
