"""src/vocab.py and src/config.py."""

import pytest

from src.config import build_parser, config_from_args, load_config, str2bool
from src.vocab import PAD, PAD_ID, UNK, UNK_ID, Vocab


def test_vocab_min_freq_order_and_specials():
    v = Vocab.build([["b", "a", "b"], ["c", "a", "b"]], min_freq=2)
    assert v.itos == [PAD, UNK, "b", "a"]            # by count, then alphabetical, c is dropped
    assert v.stoi["b"] == 2 and len(v) == 4


def test_vocab_ties_are_alphabetical():
    assert Vocab.build([["z", "y", "x"]], min_freq=1).itos[2:] == ["x", "y", "z"]


def test_encode_unknown_truncate_empty():
    v = Vocab.build([["a", "a", "b", "b"]], min_freq=2)
    assert v.encode(["a", "zzz", "b"]) == [v.stoi["a"], UNK_ID, v.stoi["b"]]
    assert v.encode(["a", "b", "a"], max_len=2) == [v.stoi["a"], v.stoi["b"]]
    assert v.encode([]) == [UNK_ID]                     # never an empty sequence


def test_token_coverage():
    v = Vocab.build([["a", "a", "a", "b"]], min_freq=2)  # 3 of 4 tokens kept
    assert v.token_coverage() == pytest.approx(0.75)


def test_vocab_save_load(tmp_path):
    v = Vocab.build([["héllo", "héllo", "x", "x"]], min_freq=2)
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos


def test_vocab_requires_specials():
    with pytest.raises(ValueError):
        Vocab(["a", "b"])
    assert PAD_ID == 0 and UNK_ID == 1


# --- config -----------------------------------------------------------------

def test_defaults_load_and_validate():
    cfg = load_config()
    assert cfg["cell_type"] == "gru" and cfg["max_len"] == 64 and cfg["evaluate_test"] is False


def test_overrides_and_unknown_keys():
    assert load_config(overrides={"cell_type": "lstm"})["cell_type"] == "lstm"
    with pytest.raises(KeyError):
        load_config(overrides={"hidden": 3})


@pytest.mark.parametrize("key, value", [("cell_type", "rnn"), ("pooling", "sum"), ("dropout", 1.0),
                                        ("hidden_size", 0), ("lr", 0), ("quick_fraction", 0)])
def test_bad_values_fail(key, value):
    with pytest.raises(ValueError):
        load_config(overrides={key: value})


def test_partial_config_file_on_top_of_defaults(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("cell_type: lstm\nhidden_size: 64\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["cell_type"] == "lstm" and cfg["hidden_size"] == 64 and cfg["max_len"] == 64
    path.write_text("hiden_size: 64\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(path)


def test_command_line_types():
    cfg = config_from_args(["--cell_type", "lstm", "--hidden_size", "256", "--lr", "5e-4",
                            "--bidirectional", "false", "--run_name", "x"])
    assert cfg["cell_type"] == "lstm" and cfg["hidden_size"] == 256 and cfg["lr"] == 5e-4
    assert cfg["bidirectional"] is False and cfg["run_name"] == "x"
    assert config_from_args([])["hidden_size"] == load_config()["hidden_size"]


def test_command_line_rejects_bad_choice():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--cell_type", "rnn"])


@pytest.mark.parametrize("text, value", [("true", True), ("False", False), ("1", True), ("no", False)])
def test_str2bool(text, value):
    assert str2bool(text) is value


def test_yaml_scientific_notation_and_empty_file(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("lr: 1e-3\nweight_decay: 1e-4\nhidden_size: 64\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["lr"] == 0.001 and cfg["weight_decay"] == 0.0001 and isinstance(cfg["hidden_size"], int)
    path.write_text("", encoding="utf-8")
    assert load_config(path) == load_config()


def test_override_types_are_converted_or_rejected():
    cfg = load_config(overrides={"bidirectional": "false", "hidden_size": 128.0, "lr": "5e-4"})
    assert cfg["bidirectional"] is False and cfg["hidden_size"] == 128 and cfg["lr"] == 5e-4
    for bad in ({"hidden_size": 12.5}, {"bidirectional": "maybe"}, {"lr": "fast"}):
        with pytest.raises(ValueError):
            load_config(overrides=bad)
