import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "traffic_audit" / "src"))

import traffic_audit
from traffic.dl_model import N_FEAT, T_IN, T_OUT, STGCN, build_adjacency


def tiny_links():
    return pd.DataFrame({
        "link_id": [1, 2, 3],
        "city": ["A", "A", "B"],
        "from_int": [10, 11, 20],
        "to_int": [11, 12, 21],
    })


def test_geohash_known_value():
    assert traffic_audit.geohash_encode(57.64911, 10.40744, 11) == "u4pruydqqvj"


def test_stuck_zero_runs():
    assert traffic_audit.stuck_zero_runs([1, 0, 0, 0, 2, 0, 0], min_len=3) == [(1, 3)]
    assert traffic_audit.stuck_zero_runs([0, 0, 0], min_len=3) == [(0, 3)]
    assert traffic_audit.stuck_zero_runs([0, 0, 1, 0], min_len=3) == []


def test_model_forward_pass():
    torch.manual_seed(0)
    A_hat = torch.tensor(build_adjacency(tiny_links()), dtype=torch.float32)
    model = STGCN(A_hat, hidden=8)
    out = model(torch.randn(2, T_IN, 3, N_FEAT))
    assert tuple(out.shape) == (2, 3, T_OUT)
    assert torch.isfinite(out).all()
