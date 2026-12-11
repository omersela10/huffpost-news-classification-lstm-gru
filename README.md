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

## Setup (M0)

Tested on Ubuntu, Python 3.12, NVIDIA RTX 5060 (CUDA 12.8).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 1. PyTorch with CUDA - pick the build for your GPU at https://pytorch.org/get-started/locally/
#    RTX 50xx (Blackwell) needs CUDA 12.8 or newer:
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Everything else
pip install -r requirements.txt
#    (exact versions we tested with: requirements-lock.txt)

# 3. NLTK data (tokenizer + stopwords)
python -m nltk.downloader punkt_tab stopwords

# 4. Pre-trained embeddings into embeddings/ (git-ignored, ~2.4 GB download)
python scripts/download_embeddings.py --names glove-6b word2vec-google-news

# 5. Check everything: packages, GPU (LSTM + GRU train step), dataset, NLTK, embeddings
python scripts/check_env.py
```

## Tests

```bash
python -m pytest tests -q
```
Unit tests for the cleaning / tokenizer and every EDA function on small hand-made
data, plus checks that the dataset facts reported in the EDA are still true.
