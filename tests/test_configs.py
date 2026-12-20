from src.utils import ROOT, load_config

CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def test_configs_exist():
    assert len(CONFIGS) >= 8


def test_all_configs_valid():
    for path in CONFIGS:
        cfg = load_config(path)
        assert cfg["name"] == path.stem


def test_baseline_is_reference():
    cfg = load_config(ROOT / "configs" / "baseline.yaml")
    assert cfg["dtype"] == "float32"
    assert cfg["steps"] == 50
    assert cfg["scheduler"] == "default"
    assert cfg["attention"] == "default"
    assert not cfg["compile"] and cfg["quantization"] == "none"


def test_same_model_and_seed_everywhere():
    cfgs = [load_config(p) for p in CONFIGS]
    assert len({c["model"] for c in cfgs}) == 1
    assert len({c["seed_base"] for c in cfgs}) == 1
