"""part_b/src/config.py: the settings file and command-line changes."""

import pytest

from part_b.src.config import DEFAULT_CONFIG, ROOT, load_config, parse_override, resolve


def test_default_config_has_the_design_settings():
    cfg = load_config()
    assert cfg["models"] == ["bert-base-uncased", "roberta-base"]
    assert cfg["num_labels"] == 8 and cfg["max_len"] == 96
    assert cfg["seeds"] == [42, 1, 2]
    assert resolve(cfg["data_path"]).exists() and resolve(cfg["split_path"]).exists()


def test_overrides_are_read_as_yaml():
    cfg = load_config(overrides=["lr=3e-5", "models=[roberta-base]", "amp=false"])
    assert cfg["lr"] == pytest.approx(3e-5)
    assert cfg["models"] == ["roberta-base"]
    assert cfg["amp"] is False
    assert load_config(overrides=["models=[roberta-base]"])["models"] == ["roberta-base"]
    assert parse_override("data_path=data/x.json") == ("data_path", "data/x.json")


def test_unknown_setting_is_an_error():
    with pytest.raises(KeyError, match="lerning_rate"):
        load_config(overrides=["lerning_rate=1e-3"])


@pytest.mark.parametrize("bad", ["lr", "=3", "lr3e-5"])
def test_override_needs_key_and_value(bad):
    with pytest.raises(ValueError):
        parse_override(bad)


def test_resolve_is_relative_to_the_repo_root(tmp_path):
    assert resolve("data/splits/split.csv") == ROOT / "data/splits/split.csv"
    assert resolve(tmp_path) == tmp_path
    assert DEFAULT_CONFIG.is_file()
