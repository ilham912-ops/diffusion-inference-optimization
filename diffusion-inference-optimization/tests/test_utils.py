import pytest

from src.utils import ROOT, get_device, load_config, set_seed


def test_get_device_explicit():
    assert get_device("cpu") == "cpu"


def test_get_device_auto_returns_valid():
    assert get_device("auto") in {"cpu", "cuda"}


def test_set_seed_runs():
    set_seed(0)


def test_load_config_missing_key(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_load_config_invalid_dtype(tmp_path):
    cfg = (ROOT / "configs" / "baseline.yaml").read_text()
    bad = tmp_path / "bad.yaml"
    bad.write_text(cfg.replace("float32", "int4", 1))
    with pytest.raises(ValueError):
        load_config(bad)
