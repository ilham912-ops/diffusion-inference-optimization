import csv

import pytest

from src.benchmark import compute_latency_stats
from src.run_experiments import FIELDS, append_row
from src.utils import percentile


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10], 95) == 10
    assert percentile([1, 2, 3, 4], 100) == 4


def test_percentile_empty():
    with pytest.raises(ValueError):
        percentile([], 95)


def test_latency_stats():
    s = compute_latency_stats([1.0, 2.0, 3.0])
    assert s["latency_mean_s"] == 2.0
    assert s["throughput_img_s"] == 0.5
    assert 2.0 < s["latency_p95_s"] <= 3.0


def test_append_row(tmp_path):
    p = tmp_path / "m.csv"
    r = {"config": "x", "n_images": 2, **compute_latency_stats([1.0, 2.0]),
         "peak_vram_gb": None, "peak_ram_gb": 1.0}
    append_row(p, r)
    append_row(p, r)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))  # noqa: SIM115
    assert len(rows) == 2 and set(rows[0]) == set(FIELDS)
