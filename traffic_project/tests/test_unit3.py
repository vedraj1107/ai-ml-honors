import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traffic import vectorized as v


@pytest.fixture(scope="module")
def net():
    links = pd.read_csv(v.DATA / "links.csv").sort_values(["city", "link_id"])
    with open(v.DATA / "signal_plans.json") as f:
        plan = json.load(f)
    return v.build_params(links, plan)[0]


def test_windows_share_memory():
    x = np.random.default_rng(0).random((100, 3))
    base = np.ascontiguousarray(x.T)
    win = v.windows_as_strided(base, 5)
    assert win.shape == (3, 96, 5)
    assert np.shares_memory(base, win)


def test_ufunc_matches_numpy():
    k = np.random.default_rng(1).uniform(0, 140, 10_000)
    assert np.allclose(v.fd_nb(k, 50.0, 20.0, 140.0, 2000.0), v.fd_numpy(k, 50.0, 20.0, 140.0, 2000.0))
    kc = 20 * 140 / 70
    assert np.isclose(v.fd_nb(kc, 50.0, 20.0, 140.0, 2000.0), 2000.0)


def test_ctm_conserves_vehicles(net):
    demand = np.full((10, net["kj"].shape[0]), 900.0)
    k0 = np.full(net["kj"].shape, 5.0)
    rec, k_end, vin, vout = v.ctm(net, demand, k0)
    gap = vin - vout - (v.vehicles(k_end, net) - v.vehicles(k0, net))
    assert np.abs(gap).max() < 1e-6
    assert (k_end >= 0).all() and (k_end <= net["kj"] + 1e-6).all()
