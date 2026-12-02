import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic import storage as s

PLAN = {"min_green": 12, "max_green": 70, "lost_time_per_phase": 4, "sat_flow_per_lane_vph": 1800}


@pytest.fixture(scope="module")
def inputs():
    links = pd.read_csv(s.DATA / "links.csv")
    sensors = pd.read_csv(s.DATA / "sensors.csv").sort_values("sensor_id").reset_index(drop=True)
    ints = pd.read_csv(s.DATA / "intersections.csv")
    flow = np.random.default_rng(0).uniform(100, 1500, (1440, len(sensors)))
    return s.signal_inputs(flow, links, sensors, ints)


def test_h5_round_trip(tmp_path):
    tensor = np.random.default_rng(1).random((2, 2880, 3, 4)).astype(np.float32)
    s.write_h5(tensor, tmp_path / "t.h5", ["A", "B"])
    part = s.read_h5_slice(tmp_path / "t.h5", 1, 100, 160)
    assert np.array_equal(part, tensor[1, 100:160])


def test_memmap_matches_in_memory(tmp_path):
    tensor = np.random.default_rng(2).random((3, 2880, 6, 4)).astype(np.float32)
    s.write_memmap(tensor, tmp_path / "t.dat")
    chunked = s.chunked_mean_speed(tmp_path / "t.dat", tensor.shape, chunk=1000)
    assert np.allclose(chunked, tensor[..., 0].mean(axis=1, dtype=np.float64))


def test_webster_greens_within_limits(inputs):
    ga, gc = s.webster(inputs["art"], inputs["ratio"], inputs["lanes_a"], inputs["lanes_c"], 1800.0, 8.0, 12.0, 70.0)
    assert ga.shape == inputs["art"].shape
    for g in (ga, gc):
        assert g.min() >= 12 and g.max() <= 70
