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
