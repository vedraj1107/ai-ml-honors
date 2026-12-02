"""Quick standalone cleaner so agents 2 and 3 can start without agent 1.
Output: data/clean_loops.csv, one row per sensor per minute, no NaN, with probe speed."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "data"
loops = pd.read_parquet(root / "loop_counts.parquet")
sens = pd.read_csv(root / "sensors.csv")
links = pd.read_csv(root / "links.csv")
wx = pd.read_csv(root / "weather.csv", parse_dates=["timestamp"])
probes = pd.read_parquet(root / "probe_gps.parquet")

# bad loop readings -> NaN -> time interpolation per sensor
loops.loc[loops["count"] < 0, "count"] = np.nan
stuck = (loops.groupby("sensor_id")["count"].transform(lambda s: s.eq(0).rolling(20, min_periods=20).min()) == 1)
daytime = loops["timestamp"].dt.hour.between(7, 20)
loops.loc[stuck & daytime & (loops["queue_m"] > 0), ["count", "occupancy_pct"]] = np.nan
loops = loops.sort_values(["sensor_id", "timestamp"])
for c in ["count", "occupancy_pct"]:
    loops[c] = loops.groupby("sensor_id")[c].transform(lambda s: s.interpolate(limit_direction="both"))

# probe speed per sensor-minute: nearest sensor in same city, within ~150 m
parts = []
for city, p in probes.groupby("city"):
    s = sens[sens.city == city].reset_index(drop=True)
    dy = (p["lat"].to_numpy()[:, None] - s["lat"].to_numpy()[None, :]) * 111_320
    dx = (p["lon"].to_numpy()[:, None] - s["lon"].to_numpy()[None, :]) * 111_320 * np.cos(np.radians(s["lat"].mean()))
    d = np.hypot(dx, dy)
    k = d.argmin(1)
    p = p.assign(sensor_id=s["sensor_id"].to_numpy()[k], dist=d[np.arange(len(p)), k])
    parts.append(p[p.dist < 150])
pr = pd.concat(parts)
pr["timestamp"] = pr["timestamp"].dt.floor("min")
spd = pr.groupby(["sensor_id", "timestamp"])["speed_kmh"].mean().rename("speed_kmh").reset_index()

df = loops.merge(spd, on=["sensor_id", "timestamp"], how="left")
df["speed_kmh"] = df.groupby("sensor_id")["speed_kmh"].transform(lambda s: s.interpolate(limit_direction="both"))
df["hour"] = df["timestamp"].dt.floor("h")
df = (df.merge(wx.rename(columns={"timestamp": "hour"}), on=["hour", "city"], how="left")
        .merge(sens[["sensor_id", "link_id"]], on="sensor_id")
        .drop(columns="hour")
        .sort_values(["sensor_id", "timestamp"]).reset_index(drop=True))
df.to_csv(root / "clean_loops.csv", index=False)
print(f"clean rows: {len(df):,}  nulls left: {int(df.isna().sum().sum())}  cols: {list(df.columns)}")
