import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "outputs"
FEATURES = ["speed", "flow", "occupancy", "queue"]
COLUMNS = ["speed_kmh", "count", "occupancy_pct", "queue_m"]
READING = np.dtype([("t", "datetime64[m]"), ("sensor", "U4"), ("speed", "f4"),
                    ("flow", "f4"), ("occupancy", "f4"), ("queue", "f4")])


def load():
    loops = pd.read_csv(DATA / "clean_loops.csv", parse_dates=["timestamp"])
    links = pd.read_csv(DATA / "links.csv")
    sensors = pd.read_csv(DATA / "sensors.csv").sort_values("sensor_id").reset_index(drop=True)
    ints = pd.read_csv(DATA / "intersections.csv")
    with open(DATA / "signal_plans.json") as f:
        plan = json.load(f)
    return loops, links, sensors, ints, plan


def ms(f, n=20):
    f()
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n * 1000


def to_records(loops):
    r = np.zeros(len(loops), READING)
    r["t"] = loops.timestamp.to_numpy()
    r["sensor"] = loops.sensor_id.to_numpy()
    r["speed"], r["flow"] = loops.speed_kmh, loops["count"] * 60
    r["occupancy"], r["queue"] = loops.occupancy_pct, loops.queue_m
    return r


def wide(loops, col):
    w = loops.pivot(index="timestamp", columns="sensor_id", values=col)
    return w.interpolate(limit_direction="both")


def build_tensor(loops, sensors):
    mats = [wide(loops, c) for c in COLUMNS]
    mats[1] = mats[1] * 60                      # flow in veh/h
    cities, blocks = [], []
    for city, g in sensors.groupby("city", sort=False):
        ids = g.sensor_id.tolist()
        blocks.append(np.stack([m[ids].to_numpy() for m in mats], axis=-1))   # time, sensor, feature
        cities.append(city)
    return np.stack(blocks).astype(np.float32), mats[0].index, cities


def write_h5(tensor, path, cities):
    with h5py.File(path, "w") as f:
        d = f.create_dataset("tensor", data=tensor, chunks=(1, 1440, tensor.shape[2], tensor.shape[3]),
                             compression="gzip", compression_opts=4)
        d.attrs["axes"] = "city,time,sensor,feature"
        d.attrs["features"] = FEATURES
        d.attrs["cities"] = cities


def read_h5_slice(path, city, a, b):
    with h5py.File(path, "r") as f:
        return f["tensor"][city, a:b]


def write_memmap(tensor, path):
    mm = np.memmap(path, dtype="float32", mode="w+", shape=tensor.shape)
    mm[:] = tensor
    mm.flush()


def chunked_mean_speed(path, shape, chunk=1440):
    mm = np.memmap(path, dtype="float32", mode="r", shape=shape)
    total = np.zeros((shape[0], shape[2]))
    for a in range(0, shape[1], chunk):
        total += mm[:, a:a + chunk, :, 0].sum(axis=1, dtype=np.float64)
    return total / shape[1]


def signal_inputs(flow, links, sensors, ints):
    # flow is (minutes, sensors) in veh/h; arterial flow at an intersection = mean of its adjacent links
    link = links.set_index("link_id")
    pos = {i: n for n, i in enumerate(ints.intersection_id)}
    m = np.zeros((len(ints), len(sensors)))
    for s, lid in enumerate(sensors.link_id):
        m[pos[link.from_int[lid]], s] = 1
        m[pos[link.to_int[lid]], s] = 1
    m /= m.sum(axis=1, keepdims=True)
    f15 = flow[: len(flow) // 15 * 15].reshape(-1, 15, flow.shape[1]).mean(axis=1)     # 15-min periods
    lanes = link.lanes.loc[sensors.link_id].to_numpy(float)
    return {"art": m @ f15.T, "lanes_a": m @ lanes, "ratio": ints.cross_ratio.to_numpy(float),
            "lanes_c": ints.cross_lanes.to_numpy(float)}


@njit(parallel=True)
def webster(art, ratio, lanes_a, lanes_c, sat, lost, gmin, gmax):
    n_int, n_per = art.shape
    ga = np.zeros((n_int, n_per))
    gc = np.zeros((n_int, n_per))
    for n in prange(n_int * n_per):
        i, t = n // n_per, n % n_per
        qa = art[i, t]
        ya = qa / (sat * lanes_a[i])
        yc = ratio[i] * qa / (sat * lanes_c[i])
        s = max(ya + yc, 1e-6)
        c0 = (1.5 * lost + 5) / (1 - min(s, 0.9))      # cap Y so the cycle stays finite
        ga[i, t] = min(max((c0 - lost) * ya / s, gmin), gmax)
        gc[i, t] = min(max((c0 - lost) * yc / s, gmin), gmax)
    return ga, gc


def delay(g, c, y):
    x = y * c / g                                             # degree of saturation
    return 0.5 * c * (1 - g / c) ** 2 / (1 - np.minimum(1, x) * g / c)


def run_plans(x, plan):
    sat, lost = plan["sat_flow_per_lane_vph"], 2 * plan["lost_time_per_phase"]
    qa, qc = x["art"], x["ratio"][:, None] * x["art"]
    ya = qa / (sat * x["lanes_a"][:, None])
    yc = qc / (sat * x["lanes_c"][:, None])
    plans = {"fixed": (np.full(qa.shape, 55.0), np.full(qa.shape, 45.0), 0),
             "webster": (*webster(qa, x["ratio"], x["lanes_a"], x["lanes_c"], sat, lost,
                                  plan["min_green"], plan["max_green"]), lost)}
    out = {}
    for name, (ga, gc, extra) in plans.items():
        c = ga + gc + extra
        d = (delay(ga, c, ya) * qa + delay(gc, c, yc) * qc) / np.maximum(qa + qc, 1e-6)
        out[name] = {"ga": ga, "gc": gc, "cycle": c, "delay": d}
    return out, qa, qc


def timing_table(res, qa, qc, ints, times):
    n_int, n_per = qa.shape
    df = pd.DataFrame({"intersection_id": np.repeat(ints.intersection_id.to_numpy(), n_per),
                       "city": np.repeat(ints.city.to_numpy(), n_per),
                       "period_start": np.tile(times[::15][:n_per], n_int),
                       "arterial_flow": qa.ravel(), "cross_flow": qc.ravel()})
    for name, r in res.items():
        df[f"green_a_{name}"], df[f"cycle_{name}"], df[f"delay_{name}"] = r["ga"].ravel(), r["cycle"].ravel(), r["delay"].ravel()
    return df


def bench_webster(x, plan):
    args = (x["art"], x["ratio"], x["lanes_a"], x["lanes_c"], plan["sat_flow_per_lane_vph"],
            2 * plan["lost_time_per_phase"], plan["min_green"], plan["max_green"])
    webster(*args)                                           # compile before timing
    return ms(lambda: webster.py_func(*args), 3), ms(lambda: webster(*args), 50)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    loops, links, sensors, ints, plan = load()
    rec = to_records(loops)
    print("record fields", rec.dtype.names, "| size per row", rec.dtype.itemsize, "bytes")

    tensor, times, cities = build_tensor(loops, sensors)
    print("tensor (city, time, sensor, feature):", tensor.shape, cities)
    write_h5(tensor, OUT / "sensors.h5", cities)
    part = read_h5_slice(OUT / "sensors.h5", 0, 480, 540)
    print("h5 slice city 0, 08:00-09:00:", part.shape, "equal to tensor:", np.array_equal(part, tensor[0, 480:540]))
    np.save(OUT / "tensor_raw.npy", tensor)
    raw, h5 = (OUT / "tensor_raw.npy").stat().st_size, (OUT / "sensors.h5").stat().st_size
    print(f"raw {raw / 1e6:.2f} MB, gzip h5 {h5 / 1e6:.2f} MB, ratio {raw / h5:.2f}x")
    (OUT / "tensor_raw.npy").unlink()

    write_memmap(tensor, OUT / "tensor.dat")
    big = chunked_mean_speed(OUT / "tensor.dat", tensor.shape)
    ref = tensor[..., 0].mean(axis=1, dtype=np.float64)
    print("memmap chunked mean speed matches in-memory:", np.allclose(big, ref), "| max diff", np.abs(big - ref).max())

    flow = wide(loops, "count").to_numpy() * 60
    x = signal_inputs(flow, links, sensors, ints)
    res, qa, qc = run_plans(x, plan)
    table = timing_table(res, qa, qc, ints, times)
    table.to_csv(OUT / "signal_timing.csv", index=False)
    print("mean delay s/veh:", {k: round(float(r["delay"].mean()), 2) for k, r in res.items()})
    print("greens webster min/max:", res["webster"]["ga"].min().round(1), res["webster"]["ga"].max().round(1))

    t_py, t_nb = bench_webster(x, plan)
    print(f"webster {x['art'].size} cases: python loop {t_py:.2f} ms, njit parallel {t_nb:.3f} ms, speed-up {t_py / t_nb:.0f}x")
    pd.DataFrame({"name": ["webster optimizer"], "baseline_ms": [t_py], "fast_ms": [t_nb]}).to_csv(OUT / "bench_unit4.csv", index=False)