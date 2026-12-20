"""Unit tests for src/preprocess.py (cleaning + tokenization)."""

import pytest

from src.preprocess import build_text, clean_text, preprocess, tokenize


class TestBuildText:
    def test_headline_and_description(self):
        assert build_text("Head", "Desc") == "Head . Desc"

    def test_empty_description_gives_headline_only(self):
        assert build_text("Head", "") == "Head"
        assert build_text("Head", "   ") == "Head"

    def test_empty_headline_gives_description_only(self):
        assert build_text("", "Desc") == "Desc"

    def test_headline_only_flag(self):
        assert build_text("Head", "Desc", use_description=False) == "Head"

    def test_none_values(self):
        assert build_text(None, None) == ""


class TestCleanText:
    def test_curly_quotes_become_straight(self):
        assert clean_text("Trump\u2019s \u201cfake\u201d") == "trump's \"fake\""

    def test_dashes_become_spaced_hyphen(self):
        assert clean_text("a\u2014b") == "a - b"

    def test_invisible_and_nonbreaking_spaces(self):
        assert clean_text("a\u00a0b\u200bc\u00add") == "a bcd"

    def test_urls_removed(self):
        assert clean_text("see https://t.co/x1 and www.example.com/page now") == "see and now"

    def test_www_inside_word_is_not_a_url(self):
        assert clean_text("Awww. so cute") == "awww. so cute"

    def test_html_entities_unescaped(self):
        assert clean_text("Q&amp;A") == "q&a"

    def test_lowercase_flag(self):
        assert clean_text("Apple") == "apple"
        assert clean_text("Apple", lowercase=False) == "Apple"

    def test_opening_quote_split_but_not_apostrophe(self):
        assert clean_text("'SNL' star's") == "' snl' star's"

    def test_whitespace_collapsed(self):
        assert clean_text("  a \n\t b  ") == "a b"


class TestTokenize:
    @pytest.mark.parametrize("text, expected", [
        ("trump's plan", ["trump", "'s", "plan"]),
        ("it isn't new", ["it", "is", "n't", "new"]),
        ("covid-19 in the u.s. today", ["covid-19", "in", "the", "u.s.", "today"]),
        # period in the middle of the text must be split off (sentence split)
        ("life. time.", ["life", ".", "time", "."]),
    ])
    def test_treebank_conventions(self, text, expected):
        assert tokenize(text) == expected

    def test_remove_stopwords(self):
        assert tokenize("the plan is new", remove_stopwords=True) == ["plan", "new"]

    def test_preprocess_end_to_end(self):
        assert preprocess("\u2018SNL\u2019 Mocks Trump\u2019s Plan.") == [
            "'", "snl", "'", "mocks", "trump", "'s", "plan", "."]


def test_ellipsis_and_rare_invisible_characters():
    # chr() keeps the test readable: 0x2026 ellipsis, 0xfeff BOM, 0x200d zero-width joiner
    assert clean_text("wait" + chr(0x2026) + "now") == "wait ... now"
    assert clean_text(chr(0xfeff) + "a" + chr(0x200d) + "b") == "ab"


class TestEnsureNltkData:
    """A new PC has no NLTK data: it is downloaded once, only when missing."""

    def _run(self, monkeypatch, present):
        import src.preprocess as pp
        downloaded = []

        def find(path):
            if path not in present:
                raise LookupError(path)

        def download(name, quiet):
            downloaded.append(name)
            present.add(dict(pp.NLTK_DATA)[name])
            return True

        monkeypatch.setattr(pp.nltk.data, "find", find)
        monkeypatch.setattr(pp.nltk, "download", download)
        pp.ensure_nltk_data.cache_clear()
        try:
            pp.ensure_nltk_data()
            pp.ensure_nltk_data()          # cached: no second check or download
        finally:
            pp.ensure_nltk_data.cache_clear()
        return downloaded

    def test_missing_data_is_downloaded_once(self, monkeypatch):
        assert self._run(monkeypatch, set()) == ["punkt_tab", "stopwords"]

    def test_present_data_is_not_downloaded(self, monkeypatch):
        import src.preprocess as pp
        assert self._run(monkeypatch, {path for _, path in pp.NLTK_DATA}) == []

    def test_failed_download_raises_a_clear_error(self, monkeypatch):
        import src.preprocess as pp

        def find(path):
            raise LookupError(path)

        monkeypatch.setattr(pp.nltk.data, "find", find)
        monkeypatch.setattr(pp.nltk, "download", lambda name, quiet: False)
        pp.ensure_nltk_data.cache_clear()
        try:
            with pytest.raises(RuntimeError, match="nltk.downloader punkt_tab"):
                pp.ensure_nltk_data()
        finally:
            pp.ensure_nltk_data.cache_clear()
