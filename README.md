# HuffPost News Classification - LSTM & GRU (NLP course project)

University NLP course project: classifying HuffPost news articles into 6-8 merged categories with LSTM and GRU models (PyTorch).

- `NLP_part_a.pdf`: project assignment (Part A)
- `data/news_category_dataset.json`: HuffPost News Category Dataset (JSON Lines, 209,527 articles, 2012-2022) from HuggingFace [`heegyu/news-category-dataset`](https://huggingface.co/datasets/heegyu/news-category-dataset), originally from [Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset). License: CC BY 4.0.
- `data/categories.md`: all original categories with article counts
- `references/`: course lecture slides used as reference material

Load the data:

```python
import pandas as pd
df = pd.read_json("data/news_category_dataset.json", lines=True)
```

## Setup

Tested on:
- Ubuntu, Python 3.12, NVIDIA RTX 5060 (CUDA 12.8)
- Windows 11, Python 3.12, CPU only (no NVIDIA GPU): environment check, tests
  and `notebooks/01_eda.ipynb` run with no errors

Disk: the embeddings are a ~2.6 GB download and ~5.9 GB extracted. Keeping both
needs ~8.5 GB (use `--delete-archives`, see step 4, to keep only ~5.9 GB).

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 1. PyTorch with CUDA - pick the build for your GPU at https://pytorch.org/get-started/locally/
#    RTX 50xx (Blackwell) needs CUDA 12.8 or newer:
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Everything else
pip install -r requirements.txt
#    (exact versions we tested with on Linux: requirements-lock.txt)

# 3. NLTK data (tokenizer + stopwords). Optional: the code downloads it when it is missing
python -m nltk.downloader punkt_tab stopwords

# 4. Pre-trained embeddings into embeddings/ (git-ignored, ~2.6 GB download)
#    --delete-archives removes the .zip / .gz after extracting (frees ~2.6 GB)
python scripts/download_embeddings.py --names glove-6b word2vec-google-news --delete-archives

# 5. Check everything: packages, GPU (LSTM + GRU train step), dataset, NLTK, embeddings
python scripts/check_env.py
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
#  If activation is blocked ("running scripts is disabled"), run once:
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip

# 1. PyTorch - NVIDIA GPU (needs a recent NVIDIA driver for CUDA 12.8):
pip install torch --index-url https://download.pytorch.org/whl/cu128
#    No NVIDIA GPU: CPU build instead (smaller download)
#    pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2-5. Same as Linux
pip install -r requirements.txt
python -m nltk.downloader punkt_tab stopwords
python scripts/download_embeddings.py --names glove-6b word2vec-google-news --delete-archives
python scripts/check_env.py
```

Windows notes:
- Use `requirements.txt`, **not** `requirements-lock.txt`. The lock file was saved
  on Linux: it pins Linux-only packages (`triton`, `nvidia-*-cu12`) and
  `torch==2.11.0+cu128`, so `pip install -r requirements-lock.txt` fails on Windows.
- If `check_env.py` says `no GPU` on a PC that has an NVIDIA card, update the
  NVIDIA driver, then re-install torch from the `cu128` index.

## Train / validation / test split

The split is fixed and committed in `data/splits/split.csv` (`row_id`, `split`): 80 / 10 / 10 %,
seed 42, stratified by the original category, articles with the same headline in the same part.
Every model trains on `train`, compares settings on `val`, and uses `test` only for the final
results. It was made once with `scripts/make_split.py`. To verify it on your PC:

```bash
python scripts/make_split.py --check
```

`notebooks/03_split.ipynb` shows the checks and the baseline score on validation.

## Training a model

All settings are in `configs/base.yaml`, and every one of them can be changed on the
command line:

```bash
python scripts/run_experiment.py                                    # GRU, default settings
python scripts/run_experiment.py --cell_type lstm --hidden_size 256 --lr 0.0005
python scripts/run_experiment.py --quick true                       # small sample, ~1 min on CPU
```

Each run adds one row to `results/runs_gru.csv` or `results/runs_lstm.csv` (settings,
validation scores, time per epoch and per validation pass, peak GPU memory), saves its
learning curve in `results/history/` and its best model in `checkpoints/`. The test part is
scored only with `--evaluate_test true`, for the final chosen models. A GPU is used when
there is one, otherwise the CPU.

- `notebooks/04_pilot.ipynb`: the first GRU and LSTM runs, and the choice of embedding.
- `notebooks/05_runtime.ipynb`: how long a run takes for each setting, and the experiment plan
  with its cost.
- `notebooks/06_gru_experiments.ipynb`: the GRU hyperparameter experiments, one setting at a
  time from the base run (the plan is in `src/sweep.py`).
- `notebooks/07_lstm_experiments.ipynb`: the same experiments for the LSTM.
- `notebooks/08_gru_vs_lstm.ipynb`: the two networks compared, setting by setting and best run
  against best run, with what each costs.
- `notebooks/09_test_evaluation.ipynb`: the final models of both networks scored once on the test
  part, next to the base runs and a TF-IDF baseline, with how sure each difference is.
- `notebooks/10_own_embeddings.ipynb`: our own Word2Vec vectors, trained on the train articles,
  against GloVe and random vectors in the final models.
- `notebooks/full_project.ipynb`: all 10 notebooks above in one, in the same order, with one
  `QUICK` and one `RETRAIN` switch at the top for every model part.

The submission ZIP (`209230879_211564240_316539535.zip`) holds the full notebook and the report at
the top (there the notebook is `full_project.ipynb`), with the project files the notebook needs (code, data, split, saved results). It is built
from the committed files:

```bash
python scripts/make_submission.py --out 209230879_211564240_316539535.zip
```

All of them load the saved results by default (seconds, any PC). `QUICK = True` trains a small
version in about a minute, and `RETRAIN = True` trains everything again.

## Part B: pre-trained models (setup)

Uses the same environment as Part A plus `transformers`. Part A does not need it.

```bash
pip install -r requirements-part-b.txt
python scripts/part_b/check_env.py                  # BERT and RoBERTa, ~1 GB download once
```

The check runs real training steps, estimates the time of one epoch, and tests INT8
quantization on the CPU. Training needs an NVIDIA GPU: on a laptop CPU one epoch takes hours.
If the GPU runs out of memory, try `--batch_size 16`.

INT8 models (`src/part_b/compress.py`) run on the CPU only, so compare their speed with the
FP32 model on the same CPU, never with a GPU. Measured on an Intel Core Ultra 7 155H, batch of
32 articles, before fine-tuning:

| Model | FP32 | INT8 | FP32 time | INT8 time |
|---|---|---|---|---|
| bert-base-uncased | 438 MB | 113 MB | 1.56 s | 0.65 s |
| roberta-base | 499 MB | 128 MB | 1.44 s | 0.58 s |

## Tests

```bash
python -m pytest tests -q
```
Unit tests for the cleaning / tokenizer and every EDA function on small hand-made
data, plus checks that the dataset facts reported in the EDA are still true.
