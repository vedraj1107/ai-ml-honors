import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic import stats_models as sm_mod  # noqa: E402


def fake_df(n=600, seed=0):
    # small synthetic 5-min table with the columns stats_models expects
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-10-01", periods=n, freq="5min")
    hour = ts.hour + ts.minute / 60
    occ = rng.uniform(2, 40, n)
    vf = 50.0
    return pd.DataFrame({
        "timestamp": ts,
        "hour": hour,
        "weather": rng.choice(["clear", "rain", "fog"], n),
        "city": rng.choice(["Nagpur", "Pune", "Indore"], n),
        "count": rng.integers(5, 40, n),
        "occupancy_pct": occ,
        "queue_m": (occ * 4 + rng.normal(0, 10, n)).clip(0),
        "rain_mm": rng.uniform(0, 3, n),
        "incident": rng.integers(0, 2, n),
        "lanes": rng.choice([2, 3], n),
        "length_m": 500.0,
        "vf_kmh": vf,
        "probe_speed": vf * rng.uniform(0.1, 1.0, n),
    })


def test_design_matrix_has_harmonics_and_interaction():
    y, X = sm_mod.design(fake_df())
    assert len(y) == len(X) == 600
    cols = " ".join(X.columns)
    assert "np.sin(2 * np.pi * hour / 24)" in cols
    assert "np.cos(4 * np.pi * hour / 24)" in cols
    assert "C(weather)" in cols and ":" in cols  # weather x harmonic terms


def test_ols_and_diagnostics(tmp_path):
    y, X = sm_mod.design(fake_df())
    model = sm_mod.fit_ols(y, X)
    d = sm_mod.diagnostics(model, X)
    assert 0 <= d["r2"] <= 1
    assert 0 <= d["bp_lm_pvalue"] <= 1
    assert 0 < d["durbin_watson"] < 4
    vif = sm_mod.vif_table(X)
    assert len(vif) == X.shape[1] - 1 and (vif >= 1).all()
    path = tmp_path / "resid.png"
    sm_mod.plot_residuals(model, path)
    assert path.exists()


def test_pipeline_structure():
    pipe = sm_mod.build_classifier()
    assert [name for name, _ in pipe.steps] == ["prep", "model"]
    assert pipe.named_steps["model"].class_weight == "balanced"
    kinds = {name for name, _, _ in pipe.named_steps["prep"].transformers}
    assert kinds == {"num", "cat"}
