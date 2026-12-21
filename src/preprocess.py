"""Text cleaning and tokenization, shared by the EDA and the models.

Everything that turns a raw article into tokens lives here, so the EDA measures
exactly the tokens the models will see. Vocabulary / encoding / padding are
added with the data pipeline.
"""

import html
import re
import unicodedata
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# NLTK data the tokenizer and the stopword list need: (download name, path inside nltk_data).
NLTK_DATA = [("punkt_tab", "tokenizers/punkt_tab"), ("stopwords", "corpora/stopwords")]

# Characters normalized before tokenizing (counts measured in the EDA).
_CHAR_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'",                      # curly single quotes -> '
    "\u201c": '"', "\u201d": '"',                      # curly double quotes -> "
    "\u2013": " - ", "\u2014": " - ", "\u2015": " - ",  # en dash, em dash, horizontal bar
    "\u2026": " ... ",                                 # ellipsis character
    "\u00a0": " ", "\u2028": " ", "\u2029": " ",       # no-break space, line/paragraph sep.
    "\u00ad": "", "\ufe0f": "", "\ufeff": "",          # soft hyphen, emoji variant, BOM
    "\u200b": "", "\u200c": "", "\u200d": "",          # zero-width space / non-joiner / joiner
    "\u200e": "", "\u200f": "",                        # left-to-right / right-to-left marks
})
_URL_RE = re.compile(r"https?://\S+|\bwww\.[\w-]+\.\S+")
_SPACE_RE = re.compile(r"\s+")
# An opening single quote ('SNL', 'Hamilton') is split off, but a quote inside a
# word (trump's, isn't) is left for the tokenizer to split as 's / n't.
_OPEN_QUOTE_RE = re.compile(r"(^|[\s(\[\"])'(?=\w)")


def build_text(headline: str, description: str, use_description: bool = True) -> str:
    """Model input text: headline, plus the description when present."""
    headline = (headline or "").strip()
    description = (description or "").strip()
    if use_description and description:
        return f"{headline} . {description}" if headline else description
    return headline


def clean_text(text: str, lowercase: bool = True) -> str:
    """Normalize quotes / dashes / spaces, unescape HTML, drop URLs."""
    text = html.unescape(text)
    # Map our characters first (NFKC would turn the ellipsis into "..." without
    # spaces), then NFKC for the rest (full-width letters, ligatures, ...).
    text = unicodedata.normalize("NFKC", text.translate(_CHAR_MAP))
    text = _URL_RE.sub(" ", text)
    text = _OPEN_QUOTE_RE.sub(r"\1' ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text.lower() if lowercase else text


@lru_cache(maxsize=1)
def ensure_nltk_data() -> None:
    """Download the NLTK data we need once, if it is missing (a new PC has none)."""
    for name, path in NLTK_DATA:
        try:
            nltk.data.find(path)
        except LookupError:
            if not nltk.download(name, quiet=True):
                raise RuntimeError(f"could not download NLTK data '{name}' "
                                   f"(run: python -m nltk.downloader {name})")
            nltk.data.find(path)


@lru_cache(maxsize=1)
def _stopword_set() -> frozenset:
    ensure_nltk_data()
    return frozenset(stopwords.words("english"))


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Split cleaned text into word tokens.

    nltk word_tokenize = sentence split + Penn Treebank rules, the same
    conventions GloVe uses ('s  n't  ``  '').
    """
    ensure_nltk_data()      # cached: a real check only on the first call
    tokens = word_tokenize(text)
    if remove_stopwords:
        stop = _stopword_set()
        tokens = [t for t in tokens if t.lower() not in stop]
    return tokens


def preprocess(text: str, lowercase: bool = True,
               remove_stopwords: bool = False) -> list[str]:
    """clean_text + tokenize in one call."""
    return tokenize(clean_text(text, lowercase), remove_stopwords)
