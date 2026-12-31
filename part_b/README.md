# Part B: pre-trained models and model compression

The same task as Part A (8 news classes, the same split), now with pre-trained transformers
(BERT, RoBERTa) and model compression (distillation, INT8 quantization, pruning). The plan is in
`design.txt`, the assignment in `NLP_part_b.pdf`.

Everything for Part B is in this folder. Part A (the repo top) is not changed: Part B only reads
its data and split and imports a few of its modules.

## Setup

Use the Part A environment (see the main `README.md`) and add the Part B packages. Run the
commands from the repo root.

**1. PyTorch**, if it is not installed yet:

```bash
# Linux or Windows with an NVIDIA GPU (RTX 50xx needs CUDA 12.8 or newer)
pip install torch --index-url https://download.pytorch.org/whl/cu128
# Windows or Linux with no NVIDIA GPU
pip install torch --index-url https://download.pytorch.org/whl/cpu
# Mac with Apple Silicon (M1 or newer)
pip install torch
```

Python 3.11 or newer. **Intel Macs cannot run Part B:** it needs PyTorch 2.6 or newer
(`transformers` 5 asks for it), and PyTorch stopped making Intel Mac builds after 2.2. On an
Intel Mac use Google Colab or another PC. Windows, Linux and Apple Silicon Macs all work.

**2. Part B packages** (pinned, also installs Part A's `requirements.txt`):

```bash
pip install -r part_b/requirements.txt
```

**3. Check the PC** (downloads BERT and RoBERTa once, about 1 GB):

```bash
python part_b/scripts/check_env.py
python part_b/scripts/check_env.py --set batch_size=16      # if the GPU runs out of memory
python part_b/scripts/check_env.py --set "models=[roberta-base]"   # one model only
```

It runs real training steps and gives the time of one epoch, checks that the weights saved in
FP16 load again with no internet, and tests INT8 quantization on the CPU. Each line says OK, WARN
or FAIL. On a PC with no NVIDIA GPU (most laptops, every Mac) it says `WARN device: CPU`: that is
expected. The CPU is fine for the notebook, inference and INT8, but training needs an NVIDIA GPU
(about 10 minutes per epoch on an 8 GB laptop GPU, about 7 hours on a CPU).

**4. Tests** (no download, a few seconds):

```bash
python -m pytest part_b/tests
```

## Training a model

One command trains one run (one model, one setting, one seed) and saves everything about it:

```bash
python part_b/scripts/train.py                                       # BERT, the base settings
python part_b/scripts/train.py --set model=roberta-base lr=3e-5 seed=1
python part_b/scripts/train.py --set head_only=true                  # only the head is trained
python part_b/scripts/train.py --set quick=true                      # 1% of the data, a minute
```

Each run gets a name from what differs from `configs/base.yaml`, for example `roberta_lr3e-05_s1`,
and a row in `results/runs.csv` (settings, scores, time per epoch, git commit). A run that is
already there is not trained again unless `--retrain` is given, so the notebooks always show the
same runs. Training stops when the validation macro-F1 has not improved for `patience` epochs
and keeps the best epoch.

| File | What |
|---|---|
| `results/runs.csv` | one row per run |
| `results/history/<run>.csv` | loss and scores after every epoch |
| `results/predictions/val/<run>.csv` | validation predictions and logits |
| `weights/<run>/` | FP16 weights and tokenizer, about 220 MB (BERT) |
| `weights/tokenizers/` | a copy of each tokenizer, so that later runs need no internet |
| `weights/teacher_logits/<teacher>.npz` | the teacher's outputs on train and val, computed once for the students |
| `results/teacher/<teacher>.csv` | how sure the teacher is on train and val (accuracy, entropy) |

Quick runs go to `results/quick/` and `weights/quick/` and are not committed.

**All the fine-tuning runs at once** (13 runs here, about 7.5 hours on an 8 GB GPU):

```bash
python part_b/scripts/sweep.py --stages lr head seeds --dry-run   # the runs and which are done
python part_b/scripts/sweep.py --stages lr head seeds             # train the ones not done yet
```

Without `--stages` the sweep runs every stage, the distillation stages below included.

It tries the learning rates in `lrs` for both models, trains one head-only run per model
(`head_only_lr`), then trains each model's best learning rate with the other seeds. When a
model is best at the lowest (or highest) rate tried, the next rate in `lrs_lower` (or
`lrs_higher`) is tried too, while it keeps improving. Runs that
are done are skipped, so after a stop (or a power cut) just start it again. On Linux and Mac,
`nohup python part_b/scripts/sweep.py > sweep.log 2>&1 &` keeps it running after the terminal
is closed.

On an 8 GB laptop GPU, one BERT epoch takes about 11 minutes and reaches a validation
macro-F1 of 0.77.

**The distillation runs** (10 runs here, about 4 hours on an 8 GB GPU), after the fine-tuning
runs, because the teacher is the better fine-tuned model:

```bash
python part_b/scripts/sweep.py --stages student_lr distill student_seeds
```

The student is the teacher's model with `student_layers` layers (every second layer of the
pre-trained model). The sweep trains it with no teacher at each rate in `student_lrs`, then
with the teacher at the best rate for every `temperatures` x `alphas` setting, then trains the
best setting and the student with no teacher with the other seeds. One student run with the
teacher, by hand:

```bash
python part_b/scripts/train.py --set model=roberta-base layers=6 lr=5e-5 teacher=roberta_s42 kd_alpha=0.1 kd_temperature=2
```

It needs the teacher's weights in `weights/roberta_s42/` (or its saved outputs in
`weights/teacher_logits/`).

**The compressed versions** (about 30 minutes, INT8 on the CPU), after the distillation runs:

```bash
python part_b/scripts/compress.py --dry-run       # the versions and which are done
python part_b/scripts/compress.py                 # build and score the ones not done yet
```

The teacher in FP16, INT8 and pruned at each level of `prune_levels`, and the best student in
FP16 and INT8, each compared with its FP32 original on the validation set. Nothing is trained:
each version is built from the saved weights. A row per version goes to
`results/compression.csv`, with the validation predictions in `results/predictions/val/` and,
for pruning, the share of zeros in each layer in `results/sparsity/`. The pruning level used
later is the highest that loses at most `prune_max_drop` of validation macro-F1.

**The test scores** (about 30 minutes), once, after everything above is chosen on validation:

```bash
python part_b/scripts/final_test.py --dry-run     # the final models and which are scored
python part_b/scripts/final_test.py               # score the ones not scored yet
```

BERT and RoBERTa at their best learning rate, the student with and without the teacher (3
seeds each), and the compressed versions. The test predictions and logits of each go to
`results/predictions/test/`. The notebook joins them with Part A's LSTM and GRU test
predictions (`results/test/` at the top of the repo), for the same articles.

**The speed** (about 40 minutes), with nothing else running on the PC and, on a laptop, the
charger in:

```bash
python part_b/scripts/benchmark.py --dry-run      # what is measured and what is done
python part_b/scripts/benchmark.py                # measure the rest
```

Model time only, on the first `latency_texts` validation texts, one at a time (batch 1) and
64 at a time (the same texts), after `latency_warmup` warm-up passes,
the median of `latency_repeats` passes, with `cpu_threads` CPU threads. CPU and GPU are
measured apart. It needs Part A's checkpoints for the LSTM and GRU. One row per model,
version, device and batch size goes to `results/benchmark.csv`.

**The error sample**: the notebook of the analysis writes `results/analysis/error_sample.csv`
once, a fixed sample of test articles that every model gets wrong. Two people fill the columns
`rater_1` and `rater_2` on their own, each with one kind per article: `label`, `several`,
`little` or `model` (the notebook explains each). The notebook then reports their agreement
(Cohen's kappa). It never writes over a filled file. In Excel, save it as "CSV UTF-8"
(plain "CSV" is read too, but may lose characters that are not in the Windows code page).

## Notebooks

One notebook per stage, `notebooks/01_data.ipynb`, `02_...`, combined into the submission
notebook `notebooks/part_b.ipynb` by

```bash
python part_b/scripts/merge_notebooks.py
```

Every stage notebook starts with the same setup cell (`QUICK`, `RETRAIN`), trains only its own
runs and loads the runs of earlier stages. Personal notebooks go in `notebooks/scratch/`, which
git ignores.

## Settings

Every setting is in `configs/base.yaml`. Scripts change a value with `--set key=value`, for
example `--set lr=3e-5 "models=[roberta-base]"`. Put a value with `[ ]` in quotes: the Mac shell
(zsh) reads `[ ]` as a file pattern. An unknown key is an error, so a typo does not go unnoticed.

## INT8 runs on the CPU

INT8 models run on the CPU only (Intel and AMD CPUs on Windows and Linux, and Apple Silicon
Macs all work, the tests run INT8 on each of their engines), so their speed is always
compared with the FP32 model on the same CPU, never with a GPU. Measured before fine-tuning:

| Model | FP32 | INT8 | Batch of 32, FP32 | Batch of 32, INT8 |
|---|---|---|---|---|
| bert-base-uncased | 438 MB | 113 MB | 1.23 s | 0.77 s |
| roberta-base | 499 MB | 128 MB | 1.16 s | 0.74 s |

## Folders

| Folder | What |
|---|---|
| `configs/` | settings |
| `src/` | the code (`part_b.src`) |
| `scripts/` | command line entry points |
| `tests/` | tests of `src/` |
| `notebooks/` | one notebook per stage and the merged submission notebook |
| `results/` | small results files (`runs.csv`, history, predictions), committed |
| `weights/` | trained weights, not committed (too big for GitHub) |
| `paper/` | the paper |
