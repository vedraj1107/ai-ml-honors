import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import float64, vectorize
from numpy.lib.stride_tricks import as_strided

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "outputs"
DT = 10                 # CTM time step in seconds
PER_MIN = 60 // DT


def load():
    loops = pd.read_csv(DATA / "clean_loops.csv", parse_dates=["timestamp"])
    links = pd.read_csv(DATA / "links.csv").sort_values(["city", "link_id"])
    sensors = pd.read_csv(DATA / "sensors.csv").sort_values("sensor_id").reset_index(drop=True)
    with open(DATA / "signal_plans.json") as f:
        plan = json.load(f)
    return loops, links, sensors, plan


def series(loops, col):
    wide = loops.pivot(index="timestamp", columns="sensor_id", values=col)
    return wide.interpolate(limit_direction="both")


def ms(f, n=50):
    f()
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n * 1000


def windows_as_strided(s, size=12):
    n = s.shape[1] - size + 1
    shape = (s.shape[0], n, size)
    strides = (s.strides[0], s.strides[1], s.strides[1])
    return as_strided(s, shape=shape, strides=strides, writeable=False)


def fd_numpy(k, vf, w, kj, qmax):
    return np.minimum(np.minimum(vf * k, qmax), w * (kj - k))


@vectorize([float64(float64, float64, float64, float64, float64)])
def fd_nb(k, vf, w, kj, qmax):
    return min(min(vf * k, qmax), w * (kj - k))


def fd_all_sets(k, p, w_scale):
    # (city, cell) x parameter sets in one call, no python loop
    w = p["w"][:, :, None] * w_scale
    vf, kj = p["vf"][:, :, None], p["kj"][:, :, None]
    qmax = vf * w * kj / (vf + w)
    return fd_nb(k[:, :, None], vf, w, kj, qmax)


def bench_ufunc(n=5_000_000):
    k = np.random.default_rng(0).uniform(0, 140, n)
    args = (50.0, 20.0, 140.0, 2000.0)
    assert np.allclose(fd_nb(k, *args), fd_numpy(k, *args))
    return ms(lambda: fd_numpy(k, *args), 5), ms(lambda: fd_nb(k, *args), 5)


def ufunc_demo(count):
    hourly = np.add.reduceat(count, np.arange(0, len(count), 60), axis=0)     # sums of 60-minute blocks, no groupby
    lanes, green = np.array([1, 2, 3]), np.array([0.40, 0.55, 0.70])
    capacity = np.multiply.outer(lanes * 1800, green)                          # every lanes x green-share pair
    cum = np.add.accumulate(count, axis=0)                                     # N(t), cumulative vehicles per sensor
    return hourly, capacity, cum


def city_cells(g, dx):
    n = np.maximum(1, np.round(g.length_m.to_numpy() / dx).astype(int))
    lanes = np.repeat(g.lanes.to_numpy(float), n)
    c = {"vf": np.repeat(g.vf_kmh.to_numpy(float), n), "w": np.repeat(g.w_kmh.to_numpy(float), n)}
    c["kj"] = np.repeat(g.kj.to_numpy(float), n) * lanes
    c["sig"] = np.zeros(n.sum(), bool)
    c["sig"][np.cumsum(n) - 1] = True
    return c, n


def build_params(links, plan):
    dx = links.vf_kmh.iloc[0] / 3.6 * DT         # cell length vf*dt in metres, all links have vf 50
    parts = [city_cells(g, dx) for _, g in links.groupby("city", sort=False)]
    width = max(len(c["vf"]) for c, _ in parts)
    p = {}
    for key in ("vf", "w", "kj"):
        p[key] = np.stack([np.pad(c[key], (0, width - len(c[key])), mode="edge") for c, _ in parts])
    p["sig"] = np.stack([np.pad(c["sig"], (0, width - len(c["sig"]))) for c, _ in parts])
    p["qmax"] = p["vf"] * p["w"] * p["kj"] / (p["vf"] + p["w"])
    p["kc"] = p["w"] * p["kj"] / (p["vf"] + p["w"])
    p["offset"] = np.tile(np.arange(width) * DT, (len(parts), 1))   # green wave along the arterial
    p["last"] = np.array([np.flatnonzero(c["sig"])[-1] for c, _ in parts])   # last real cell
    p["dx"] = dx / 1000
    p["cycle"], p["green"] = plan["cycle_sec"], plan["arterial_green_sec"]
    where = {}
    for ci, ((_, g), (_, n)) in enumerate(zip(links.groupby("city", sort=False), parts)):
        start = np.cumsum(n) - n
        for lid, st, size in zip(g.link_id, start, n):
            where[lid] = (ci, st + size // 2)     # sensor sits at the link midpoint
    return p, where


def sending(k, p):
    return fd_nb(np.minimum(k, p["kc"]), p["vf"], p["w"], p["kj"], p["qmax"])


def receiving(k, p):
    return fd_nb(np.maximum(k, p["kc"]), p["vf"], p["w"], p["kj"], p["qmax"])


def green_share(t, p):
    phase = (t - p["offset"]) % p["cycle"]
    return np.clip((p["green"] - phase) / DT, 0, 1)    # share of this step that is green


def ctm(p, demand, k0=None, exit_flow=None):
    # demand, exit_flow: (minutes, cities) in veh/h; exit_flow limits discharge at the end of the real arterial
    city = np.arange(len(demand[0]))
    k = np.zeros_like(p["kj"]) if k0 is None else k0.copy()
    dth = DT / 3600
    rec = np.zeros((len(demand),) + k.shape, np.float32)
    vin, vout = np.zeros(k.shape[0]), np.zeros(k.shape[0])
    for s in range(len(demand) * PER_MIN):
        S, R = sending(k, p), receiving(k, p)
        y = np.empty_like(k)
        y[:, :-1] = np.minimum(S[:, :-1], R[:, 1:])
        y[:, -1] = S[:, -1]
        y = np.where(p["sig"], np.minimum(y, green_share(s * DT, p) * p["qmax"]), y)
        if exit_flow is not None:
            y[city, p["last"]] = np.minimum(y[city, p["last"]], np.maximum(exit_flow[s // PER_MIN], 200))   # a zero-count minute must not block the exit
        q_in = np.minimum(demand[s // PER_MIN], R[:, 0])
        k = k + dth / p["dx"] * (np.hstack([q_in[:, None], y[:, :-1]]) - y)
        vin += q_in * dth
        vout += y[:, -1] * dth
        if (s + 1) % PER_MIN == 0:
            rec[s // PER_MIN] = k
    return rec, k, vin, vout


def vehicles(k, p):
    return k.sum(axis=1) * p["dx"]


def sim_vs_obs(rec, p, where, sensors, flow, speed, rows):
    ci = np.array([where[l][0] for l in sensors.link_id])
    cj = np.array([where[l][1] for l in sensors.link_id])
    k_sim = rec[rows][:, ci, cj]
    par = [p[x][ci, cj] for x in ("vf", "w", "kj", "qmax")]
    q = fd_nb(k_sim, *par)
    v_sim = np.where(k_sim > 1e-3, q / np.maximum(k_sim, 1e-3), par[0])
    k_obs = np.minimum(flow[rows] / np.maximum(speed[rows], 5), par[2])    # speed ~0 would blow up flow/speed
    return k_sim, v_sim, k_obs, speed[rows]


def errors(sim, obs):
    return {"mae": np.abs(sim - obs).mean(), "rmse": np.sqrt(((sim - obs) ** 2).mean())}


def peak_rows(times):
    days = times[times.dayofweek < 5].normalize().unique()
    day = days[1] if len(days) > 1 else days[0]
    return np.where((times >= day + pd.Timedelta(hours=8)) & (times < day + pd.Timedelta(hours=9)))[0]


def end_link_flow(flow, links, sensors, which):
    pos = {l: i for i, l in enumerate(sensors.link_id)}
    ends = links.groupby("city", sort=False).link_id.agg(which)
    return flow[:, [pos[l] for l in ends]]


if __name__ == "__main__":
    loops, links, sensors, plan = load()
    speed_df, count_df = series(loops, "speed_kmh"), series(loops, "count")
    speed, count = speed_df.to_numpy(), count_df.to_numpy()
    flow = count * 60

    base = np.ascontiguousarray(speed.T)           # (sensor, time)
    win = windows_as_strided(base)                 # (sensor, window start, 12) view, no copy
    print("strided windows", win.shape, "shares memory:", np.shares_memory(base, win),
          "| view bytes", win.nbytes, "vs base bytes", base.nbytes)

    hourly, capacity, cum = ufunc_demo(count)
    print("hourly totals", hourly.shape, "| capacity table", capacity.shape,
          "| total vehicles S001", cum[-1, 0])

    t_np, t_nb = bench_ufunc()
    print(f"fundamental diagram 5M points: numpy {t_np:.1f} ms, numba ufunc {t_nb:.1f} ms, speed-up {t_np / t_nb:.2f}x")

    p, where = build_params(links, plan)
    scale = np.array([0.8, 1.0, 1.2])
    print("fd all sets", fd_all_sets(0.3 * p["kj"], p, scale).shape, "(city, cell, parameter set)")

    demand = end_link_flow(flow, links, sensors, "first")
    exit_flow = end_link_flow(flow, links, sensors, "last")
    rows = peak_rows(speed_df.index)
    t0 = time.perf_counter()
    rec, k_end, vin, vout = ctm(p, demand, exit_flow=exit_flow)
    k_sim, v_sim, k_obs, v_obs = sim_vs_obs(rec, p, where, sensors, flow, speed, rows)
    print(f"CTM {rec.shape[0] * PER_MIN} steps, {p['kj'].shape} cells, {time.perf_counter() - t0:.1f} s")
    gap = vin - vout - vehicles(k_end, p)
    print("mass balance (in - out - stored), vehicles per city:", gap.round(6))
    print("morning peak speed error (km/h):", {k: round(float(v), 2) for k, v in errors(v_sim, v_obs).items()})
    peak = pd.DataFrame({"minute": range(len(rows)), "density_sim": k_sim.mean(axis=1), "density_obs": k_obs.mean(axis=1),
                         "speed_sim": v_sim.mean(axis=1), "speed_obs": v_obs.mean(axis=1)})
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "ctm_density.npy", rec)
    peak.to_csv(OUT / "ctm_peak.csv", index=False)
    pd.DataFrame({"name": ["fundamental diagram ufunc"], "baseline_ms": [t_np], "fast_ms": [t_nb]}).to_csv(OUT / "bench_unit3.csv", index=False)