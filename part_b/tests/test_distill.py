"""part_b/src/distill.py, the student model, the distillation sweep and its tables (tiny model,
CPU)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from part_b.src import runs as runs_mod
from part_b.src import report, sweep
from part_b.src.config import load_config
from part_b.src.distill import confidence_table, entropy, kd_loss, logits_file
from part_b.src.models import build_model, count_parameters, keep_layers
from part_b.src.runs import load_runs, run_name, train_and_save
from part_b.src.train import fit


def test_keep_layers_every_second():
    assert keep_layers(12, 6) == [0, 2, 4, 6, 8, 10]
    assert keep_layers(12, 12) == list(range(12)) and keep_layers(2, 1) == [0]
    with pytest.raises(ValueError):
        keep_layers(12, 13)


def test_student_has_fewer_layers_and_loads_back(tiny_model_dir, tmp_path):
    from transformers import AutoModelForSequenceClassification

    full = build_model(str(tiny_model_dir), 3, 0.1)
    student = build_model(str(tiny_model_dir), 3, 0.1, layers=1)
    assert len(student.bert.encoder.layer) == 1 and student.config.num_hidden_layers == 1
    assert count_parameters(student)[1] < count_parameters(full)[1]
    # the kept layer is the pre-trained first layer, not a new one
    a, b = full.bert.encoder.layer[0], student.bert.encoder.layer[0]
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    student.save_pretrained(tmp_path / "s")
    again = AutoModelForSequenceClassification.from_pretrained(tmp_path / "s")
    assert len(again.bert.encoder.layer) == 1


def test_kd_loss():
    torch.manual_seed(0)
    s, t = torch.randn(5, 4), torch.randn(5, 4)
    y = torch.tensor([0, 1, 2, 3, 0])
    assert torch.allclose(kd_loss(s, t, y, 1.0, 4.0), F.cross_entropy(s, y))   # no teacher
    # the teacher part is 0 when the student already gives the teacher's outputs
    assert torch.allclose(kd_loss(t, t, y, 0.0, 2.0), torch.tensor(0.0), atol=1e-6)
    soft = kd_loss(s, t, y, 0.0, 2.0)
    kl = F.kl_div(F.log_softmax(s / 2, 1), F.softmax(t / 2, 1), reduction="batchmean")
    assert torch.allclose(soft, 4 * kl)                                          # T^2 = 4
    mix = kd_loss(s, t, y, 0.5, 2.0)
    assert torch.allclose(mix, 0.5 * F.cross_entropy(s, y) + 0.5 * soft)


def test_entropy_and_confidence():
    z = np.array([[100.0, 0, 0, 0, 0, 0, 0, 0], [0.0] * 8], dtype=np.float32)
    assert entropy(z) == pytest.approx([0.0, 3.0], abs=1e-4)          # sure, and all 8 equal
    assert entropy(z[:1] / 50, 4.0)[0] > entropy(z[:1] / 50)[0]       # T softens
    t = confidence_table({"train": z, "val": z}, {"train": np.array([0, 1]),
                                                  "val": np.array([0, 0])}, [2.0])
    assert list(t.index) == ["train", "val"] and t.loc["train", "accuracy"] == 0.5
    assert {"entropy T=1", "entropy T=2", "mean top probability"} <= set(t.columns)


def test_run_names_of_students():
    base = load_config()
    student = {**base, "model": "roberta-base", "layers": 6}
    assert run_name(student) == "roberta_L6_s42"
    assert run_name({**student, "teacher": "roberta_s42", "kd_alpha": 0.1,
                     "kd_temperature": 2.0}) == "roberta_L6_a0.1_T2_s42"


def test_old_runs_csv_gets_the_new_settings(tiny_cfg):
    path = runs_mod.results_dir(tiny_cfg) / "runs.csv"
    path.parent.mkdir(parents=True)
    old = [c for c in runs_mod.COLUMNS if c not in ("layers", "teacher", "kd_alpha",
                                                     "kd_temperature")]
    pd.DataFrame([{c: 0 for c in old} | {"run_name": "bert_s42", "teacher": None}])[old] \
        .to_csv(path, index=False)
    runs = load_runs(tiny_cfg)
    assert runs.layers.iloc[0] == 0 and runs.teacher.iloc[0] == ""
    assert runs.kd_alpha.iloc[0] == 1.0


def test_a_student_without_teacher_cannot_use_the_teacher_loss(tiny_cfg, tiny_articles):
    with pytest.raises(ValueError, match="teacher"):
        fit({**tiny_cfg, "kd_alpha": 0.5}, tiny_articles, torch.device("cpu"), log=lambda m: None)


def test_a_student_learns_from_a_saved_teacher(tiny_cfg, more_articles, monkeypatch):
    monkeypatch.setattr("part_b.src.data.load_articles", lambda cfg: more_articles)
    cpu = torch.device("cpu")
    quiet = {"log": lambda m: None}
    teacher_cfg = {**tiny_cfg, "lr": 5e-3, "max_epochs": 3}
    train_and_save(teacher_cfg, cpu, **quiet)
    teacher = run_name(teacher_cfg)
    student = {**teacher_cfg, "layers": 1, "teacher": teacher, "kd_alpha": 0.5,
               "kd_temperature": 2.0}
    row = train_and_save(student, cpu, **quiet)
    assert row["total_params"] < load_runs(tiny_cfg).set_index("run_name").loc[
        teacher, "total_params"]
    assert logits_file(student, teacher).is_file()                    # computed once, kept
    conf = pd.read_csv(runs_mod.results_dir(student) / "teacher" / f"{teacher}.csv",
                       index_col="split")
    assert list(conf.index) == ["train", "val"]
    # the second student reuses the saved outputs: the teacher's weights are not needed
    import shutil
    shutil.rmtree(runs_mod.weights_path(teacher_cfg))
    train_and_save({**student, "kd_temperature": 4.0}, cpu, **quiet)
    # other tokens (or a teacher trained again) do not reuse them: here the weights are gone
    with pytest.raises(FileNotFoundError, match="teacher"):
        train_and_save({**student, "max_len": student["max_len"] - 8}, cpu, **quiet)


def test_a_missing_teacher_is_a_clear_error(tiny_cfg, tiny_articles):
    with pytest.raises(FileNotFoundError, match="teacher"):
        fit({**tiny_cfg, "layers": 1, "teacher": "no_such_run", "kd_alpha": 0.5},
            tiny_articles, torch.device("cpu"), log=lambda m: None)


# --- the distillation sweep (no training) ---

@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c.update(results_dir=str(tmp_path / "results"), weights_dir=str(tmp_path / "weights"),
             lrs_lower=[], lrs_higher=[])
    return c


def save(cfg, run, f1):
    row = {c: 0 for c in runs_mod.COLUMNS} | {k: run[k] for k in runs_mod.RUN_KEYS} | {
        "run_name": run_name(run), "val_macro_f1": f1}
    runs_mod.save_row(cfg, row)


def fine_tuned(cfg):
    """The fine-tuning runs, RoBERTa the better model at 2e-5."""
    for stage in sweep.STAGES:
        for r in sweep.stage_runs(cfg, stage):
            f1 = 0.6 if r["head_only"] else (0.79 if r["model"] == "roberta-base" else 0.78)
            save(cfg, r, f1 + (0.001 if r["lr"] == 2e-5 else 0))


def test_the_distillation_plan(cfg):
    fine_tuned(cfg)
    lr_plan = sweep.stage_runs(cfg, "student_lr")
    assert [run_name(r) for r in lr_plan] == ["roberta_L6_s42", "roberta_L6_lr5e-05_s42"]
    assert all(r["teacher"] == "" and r["kd_alpha"] == 1.0 for r in lr_plan)
    with pytest.raises(ValueError, match="student learning-rate"):
        sweep.stage_runs(cfg, "distill")
    save(cfg, lr_plan[0], 0.70)
    save(cfg, lr_plan[1], 0.72)                                   # 5e-5 is better
    kd = sweep.stage_runs(cfg, "distill")
    assert [run_name(r) for r in kd] == [
        "roberta_L6_lr5e-05_a0.1_T2_s42", "roberta_L6_lr5e-05_a0.5_T2_s42",
        "roberta_L6_lr5e-05_a0.1_T4_s42", "roberta_L6_lr5e-05_a0.5_T4_s42"]
    assert all(r["teacher"] == "roberta_s42" and r["layers"] == 6 for r in kd)
    for r, f1 in zip(kd, [0.73, 0.74, 0.75, 0.74]):
        save(cfg, r, f1)
    assert [run_name(r) for r in sweep.stage_runs(cfg, "student_seeds")] == [
        "roberta_L6_lr5e-05_a0.1_T4_s1", "roberta_L6_lr5e-05_a0.1_T4_s2",
        "roberta_L6_lr5e-05_s1", "roberta_L6_lr5e-05_s2"]


def test_the_teacher_ignores_the_student_settings_of_the_command_line(cfg):
    fine_tuned(cfg)
    teacher = run_name(sweep.teacher_run({**cfg, "layers": 6, "kd_temperature": 2.0}))
    assert teacher == "roberta_s42"


def test_the_students_copy_the_teachers_settings(cfg):
    fine_tuned(cfg)
    teacher = sweep.teacher_run(cfg)
    control = sweep.stage_runs(cfg, "student_lr")[0]
    same = [k for k in runs_mod.RUN_KEYS if k not in ("layers", "lr", "teacher", "kd_alpha",
                                                       "kd_temperature")]
    assert all(control[k] == teacher[k] for k in same)


def test_the_distillation_tables(cfg):
    fine_tuned(cfg)
    lr_plan = sweep.stage_runs(cfg, "student_lr")
    with pytest.raises(ValueError, match="not done yet"):
        report.student_lr_table(cfg, load_runs(cfg))
    save(cfg, lr_plan[0], 0.72)                                   # 2e-5 is better here
    save(cfg, lr_plan[1], 0.70)
    for r, f1 in zip(sweep.stage_runs(cfg, "distill"), [0.73, 0.74, 0.75, 0.74]):
        save(cfg, r, f1)
    for r, f1 in zip(sweep.stage_runs(cfg, "student_seeds"), [0.76, 0.74, 0.71, 0.73]):
        save(cfg, r, f1)
    runs = load_runs(cfg)

    lr = report.student_lr_table(cfg, runs)
    assert list(lr.index) == ["2e-05", "5e-05"] and list(lr["val macro-F1"]) == [0.72, 0.70]
    kd = report.distill_table(cfg, runs)
    assert list(kd.index) == ["T = 2", "T = 4"] and list(kd.columns) == ["alpha 0.1", "alpha 0.5"]
    assert kd.loc["T = 4", "alpha 0.1"].startswith("0.7500")
    s = report.distill_summary(cfg, runs)
    assert list(s.index) == ["teacher", "student with the teacher (T=4, alpha=0.1)",
                             "student with no teacher"]
    assert list(s.layers) == [12, 6, 6] and (s.seeds == 3).all()
    assert list(s["learning rate"]) == ["2e-05", "2e-05", "2e-05"]
    assert s["val macro-F1 mean"].tolist() == pytest.approx([0.791, 0.75, 0.72], abs=1e-4)
