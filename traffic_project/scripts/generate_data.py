"""Builds the synthetic multi-city arterial dataset into data/. Run once."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(46)
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)

CITIES = {"Nagpur": (21.1458, 79.0882), "Pune": (18.5204, 73.8567), "Indore": (22.7196, 75.8577)}
N_INT = 7            # intersections per arterial -> 6 links per city
DAYS = 7
CYCLE, GREEN = 100, 55
SAT_PER_LANE = 30    # veh/min/lane at saturation
VEH_LEN = 7.5        # metres of road per queued vehicle

# network ----------------------------------------------------------------
ints, links, sensors = [], [], []
iid = lid = 0
for city, (lat0, lon0) in CITIES.items():
    lengths = rng.integers(350, 650, N_INT - 1)
    m_per_deg = 111_320 * np.cos(np.radians(lat0))
    x = np.concatenate([[0], np.cumsum(lengths)])
    first = iid + 1
    for k in range(N_INT):
        iid += 1
        ints.append(dict(intersection_id=iid, city=city, name=f"{city[:3].upper()}-J{k + 1}",
                         lat=round(lat0 + rng.normal(0, 0.00005), 6), lon=round(lon0 + x[k] / m_per_deg, 6),
                         cross_lanes=int(rng.choice([1, 2])), cross_ratio=round(rng.uniform(0.25, 0.5), 2)))
    for k in range(N_INT - 1):
        lid += 1
        a, b = ints[first - 1 + k], ints[first + k]
        lanes = int(rng.choice([2, 2, 3]))
        links.append(dict(link_id=lid, city=city, from_int=a["intersection_id"], to_int=b["intersection_id"],
                          length_m=int(lengths[k]), lanes=lanes, vf_kmh=50, w_kmh=20, kj=140,
                          demand_scale=round(rng.uniform(0.85, 1.25), 2)))
        sensors.append(dict(sensor_id=f"S{lid:03d}", link_id=lid, city=city,
                            lat=round((a["lat"] + b["lat"]) / 2, 6), lon=round((a["lon"] + b["lon"]) / 2, 6)))

inter = pd.DataFrame(ints); lk = pd.DataFrame(links); sens = pd.DataFrame(sensors)
inter.to_csv(OUT / "intersections.csv", index=False)
lk.to_csv(OUT / "links.csv", index=False)
sens.to_csv(OUT / "sensors.csv", index=False)

# time + weather ---------------------------------------------------------
ts = pd.date_range("2026-10-01", periods=DAYS * 1440, freq="min")
T, L = len(ts), len(lk)
hour = (ts.hour + ts.minute / 60).to_numpy()
profile = 0.25 + 0.85 * np.exp(-(hour - 8.5) ** 2 / 2.2) + 0.95 * np.exp(-(hour - 18) ** 2 / 2.8)
profile = profile * np.where(ts.dayofweek.to_numpy() >= 5, 0.7, 1.0)

wx_rows, wx_min = [], {}
hrs = pd.date_range(ts[0], ts[-1], freq="h")
for city in CITIES:
    state, seq = 0, []
    for _ in hrs:
        r = rng.random()
        if state == 0: state = 1 if r < 0.06 else (2 if r < 0.08 else 0)
        elif state == 1: state = 0 if r < 0.25 else 1
        else: state = 0 if r < 0.35 else 2
        seq.append(state)
    seq = np.array(seq)
    names = np.array(["clear", "rain", "fog"])[seq]
    rain = np.where(seq == 1, rng.uniform(1, 12, len(seq)), 0).round(1)
    wx_rows.append(pd.DataFrame({"timestamp": hrs, "city": city, "weather": names, "rain_mm": rain}))
    wx_min[city] = np.repeat(seq, 60)[:T]
pd.concat(wx_rows).to_csv(OUT / "weather.csv", index=False)

# incidents (capacity drops) ---------------------------------------------
inc = pd.DataFrame({
    "incident_id": np.arange(1, 41),
    "link_id": rng.integers(1, L + 1, 40),
    "start": rng.choice(ts[:-200], 40),
    "duration_min": rng.integers(20, 90, 40),
    "kind": rng.choice(["accident", "breakdown", "roadwork"], 40),
})
inc.to_csv(OUT / "incidents.csv", index=False)
cap_factor = np.ones((T, L))
for _, r in inc.iterrows():
    s = int((pd.Timestamp(r.start) - ts[0]).total_seconds() // 60)
    cap_factor[s:s + r.duration_min, int(r.link_id) - 1] = 0.5

# per-minute dynamics: queue builds when arrivals > discharge -------------
lanes = lk["lanes"].to_numpy(); length = lk["length_m"].to_numpy(); scale = lk["demand_scale"].to_numpy()
wx = np.stack([wx_min[c] for c in lk["city"]], axis=1)             # (T, L) 0/1/2
dem_f = np.select([wx == 1, wx == 2], [0.93, 0.95], 1.0)
cap_w = np.select([wx == 1, wx == 2], [0.88, 0.9], 1.0)
spd_w = np.select([wx == 1, wx == 2], [0.92, 0.85], 1.0)

lam = 960 / 60 * lanes * scale * profile[:, None] * dem_f           # veh/min
arrivals = rng.poisson(lam)
cap = SAT_PER_LANE * lanes * (GREEN / CYCLE) * cap_w * cap_factor   # veh/min
q = np.zeros(L); Q = np.zeros((T, L)); D = np.zeros((T, L))
store = (length / 1000) * lanes * 140 * 0.9
for t in range(T):
    d = np.minimum(q + arrivals[t], cap[t])
    q = np.minimum(q + arrivals[t] - d, store)
    Q[t], D[t] = q, d

dens = np.minimum((Q + arrivals) / ((length / 1000) * lanes), 140 * 0.97)
speed = np.clip(50 * (1 - dens / 140) * spd_w + rng.normal(0, 1.5, (T, L)), 3, 50)
occ = np.clip(100 * dens / 140 * 1.2 + rng.normal(0, 1, (T, L)), 0, 100)
queue_m = Q * VEH_LEN / lanes

# loop table (dirty on purpose) ------------------------------------------
loops = pd.DataFrame({
    "timestamp": np.repeat(ts.to_numpy(), L),
    "sensor_id": np.tile(sens["sensor_id"].to_numpy(), T),
    "city": np.tile(sens["city"].to_numpy(), T),
    "count": D.ravel().astype(float),
    "occupancy_pct": occ.ravel().round(1),
    "queue_m": queue_m.ravel().round(1),
})
n = len(loops)
miss = rng.choice(n, int(0.004 * n), replace=False)
loops.loc[miss, ["count", "occupancy_pct"]] = np.nan
err = rng.choice(n, int(0.002 * n), replace=False)
loops.loc[err, "count"] = -1
for _ in range(10):                      # stuck detector: zeros for 30-90 min in daytime
    s = int(rng.integers(0, L)); st = int(rng.integers(0, T - 200))
    st = st - st % 1440 + 480 + st % 300
    ln = int(rng.integers(30, 90))
    idx = np.arange(st, min(st + ln, T)) * L + s
    loops.loc[idx, ["count", "occupancy_pct"]] = 0
loops.to_parquet(OUT / "loop_counts.parquet", index=False)

# probe GPS pings near each detector -------------------------------------
n_ping = rng.poisson(1.5, (T, L))
tt, ll = np.nonzero(n_ping)
rep = n_ping[tt, ll]
tt, ll = np.repeat(tt, rep), np.repeat(ll, rep)
probes = pd.DataFrame({
    "timestamp": ts.to_numpy()[tt] + pd.to_timedelta(rng.integers(0, 60, len(tt)), unit="s").to_numpy(),
    "vehicle_id": rng.integers(10_000, 90_000, len(tt)),
    "city": sens["city"].to_numpy()[ll],
    "lat": (sens["lat"].to_numpy()[ll] + rng.uniform(-0.0003, 0.0003, len(tt))).round(6),
    "lon": (sens["lon"].to_numpy()[ll] + rng.uniform(-0.0004, 0.0004, len(tt))).round(6),
    "speed_kmh": np.clip(speed[tt, ll] + rng.normal(0, 4, len(tt)), 0, 60).round(1),
})
probes.to_parquet(OUT / "probe_gps.parquet", index=False)

with open(OUT / "signal_plans.json", "w") as f:
    json.dump({"cycle_sec": CYCLE, "arterial_green_sec": GREEN, "min_green": 12, "max_green": 70,
               "lost_time_per_phase": 4, "sat_flow_per_lane_vph": 1800, "phases": ["ARTERIAL", "CROSS"]}, f, indent=2)

spill = (queue_m > 0.8 * length).mean()
print(f"loops {len(loops):,} | probes {len(probes):,} | links {L} | spillback share {spill:.1%}")
print("speed mean/min/max", speed.mean().round(1), speed.min().round(1), speed.max().round(1))
