from pathlib import Path

import numpy as np
import pandas as pd

try:
    from traffic import io_utils, models
except ImportError:
    try:
        from src.traffic import io_utils, models
    except ImportError:
        import io_utils
        import models

MAX_M = 150
EFF_LEN_M = 6.5  # starting guess for vehicle plus detector length, rescaled from probes

OUT_COLS = ["timestamp", "sensor_id", "link_id", "city", "count", "occupancy_pct",
            "queue_m", "speed_kmh", "weather", "rain_mm",
            "probe_speed", "probe_n", "loop_speed", "incident", "spillback",
            "length_m", "lanes", "vf_kmh", "repaired"]


def ns(s):
    return pd.to_datetime(s).astype("datetime64[ns]")


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def match_probes(probes, sensors, max_m=MAX_M):
    # per city: ping x sensor distance matrix by broadcasting, keep the nearest sensor
    parts = []
    for city, p in probes.groupby("city"):
        s = sensors[sensors["city"] == city]
        if s.empty:
            continue
        d = haversine_m(p["lat"].to_numpy()[:, None], p["lon"].to_numpy()[:, None],
                        s["lat"].to_numpy()[None, :], s["lon"].to_numpy()[None, :])
        nearest = d.argmin(axis=1)
        parts.append(p.assign(sensor_id=s["sensor_id"].to_numpy()[nearest],
                              dist_m=d[np.arange(len(p)), nearest]))
    return pd.concat(parts, ignore_index=True).query("dist_m <= @max_m")


def probe_agg(matched, freq="1min"):
    return (matched
            .assign(timestamp=lambda d: d["timestamp"].dt.floor(freq))
            .groupby(["sensor_id", "timestamp"], as_index=False)
            .agg(speed_kmh=("speed_kmh", "mean"), probe_n=("speed_kmh", "size")))


def fill_gaps(df, col):
    return df.groupby("sensor_id")[col].transform(lambda s: s.interpolate(limit_direction="both"))


def flag_incidents(df, incidents):
    inc = incidents.assign(start=ns(incidents["start"]),
                           end=lambda d: d["start"] + pd.to_timedelta(d["duration_min"], unit="m"))
    hit = (df[["timestamp", "link_id"]].rename_axis("row").reset_index()
           .merge(inc[["link_id", "start", "end"]], on="link_id")
           .query("start <= timestamp < end"))
    return df.assign(incident=df.index.isin(hit["row"]).astype(int))


def calibrate(df):
    # speed = flow / density and density ~ 1 / length, so one scale factor fixes the bias
    both = df.dropna(subset=["probe_speed"]).query("raw_speed > 0")
    scale = (both["probe_speed"] / both["raw_speed"]).median()
    print(f"loop speed scale {scale:.2f} (effective length {EFF_LEN_M * scale:.1f} m)")
    return (df.assign(loop_speed=(df["raw_speed"] * scale).clip(upper=df["vf_kmh"]))
              .drop(columns="raw_speed"))


def reconcile(loops, probes, sensors, links, weather, incidents, net):
    loops = loops.assign(timestamp=ns(loops["timestamp"]))
    probes = probes.assign(timestamp=ns(probes["timestamp"]))
    weather = weather.assign(timestamp=ns(weather["timestamp"])).rename(columns={"timestamp": "hour"})

    minute = probe_agg(match_probes(probes, sensors), "1min")
    merged = loops.merge(minute, on=["timestamp", "sensor_id"], how="left")
    fixed, repair = models.repair_network(net, merged)

    table = (fixed
             .sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
             .rename(columns={"speed_kmh": "probe_speed"})
             .assign(probe_n=lambda d: d["probe_n"].fillna(0).astype(int),
                     hour=lambda d: d["timestamp"].dt.floor("h"))
             .merge(sensors[["sensor_id", "link_id"]], on="sensor_id")
             .merge(links[["link_id", "length_m", "lanes", "vf_kmh"]], on="link_id")
             .merge(weather, on=["hour", "city"], how="left")
             .sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
             .pipe(flag_incidents, incidents)
             .query("count >= 0")  # guard: repair must leave no error codes
             .assign(weather=lambda d: d["weather"].fillna("clear"),
                     rain_mm=lambda d: d["rain_mm"].fillna(0),
                     occupancy_pct=lambda d: fill_gaps(d, "occupancy_pct"),
                     queue_m=lambda d: fill_gaps(d, "queue_m"))
             .assign(density=lambda d: d["occupancy_pct"] / 100 * 1000 / EFF_LEN_M,
                     flow_lane=lambda d: d["count"] * 60 / d["lanes"])
             .assign(raw_speed=lambda d: d["flow_lane"] / d["density"].where(d["density"] > 1))
             .pipe(calibrate)
             .assign(speed_kmh=lambda d: d["probe_speed"].fillna(d["loop_speed"]))
             .assign(speed_kmh=lambda d: fill_gaps(d, "speed_kmh"),
                     spillback=lambda d: (d["queue_m"] > 0.8 * d["length_m"]).astype(int))
             .filter(items=OUT_COLS))
    return table, repair


def to_5min(df):
    return (df
            .assign(t5=lambda d: d["timestamp"].dt.floor("5min"))
            .groupby(["sensor_id", "link_id", "city", "t5"], as_index=False)
            .agg(count=("count", "sum"), occupancy_pct=("occupancy_pct", "mean"),
                 queue_m=("queue_m", "max"), speed_kmh=("speed_kmh", "mean"),
                 loop_speed=("loop_speed", "mean"), probe_speed=("probe_speed", "mean"),
                 probe_n=("probe_n", "sum"), incident=("incident", "max"),
                 rain_mm=("rain_mm", "mean"), weather=("weather", "first"))
            .rename(columns={"t5": "timestamp"}))


def speed_matrix(df):
    return df.pivot_table(index="timestamp", columns="sensor_id", values="speed_kmh", aggfunc="mean")


def to_long(wide):
    return wide.reset_index().melt(id_vars="timestamp", var_name="sensor_id", value_name="speed_kmh")


def city_hour_summary(df):
    return (df.assign(hour=lambda d: d["timestamp"].dt.hour)
            .groupby(["city", "hour"], as_index=False)
            .agg(speed=("speed_kmh", "mean"), flow=("count", "mean"), queue=("queue_m", "mean"),
                 spillback_rate=("spillback", "mean"), incident_share=("incident", "mean")))


def discrepancy(df):
    # loop speed proxy vs probe speed, only minutes where both exist
    both = df.dropna(subset=["probe_speed", "loop_speed"])
    rows = []
    for sid, g in both.groupby("sensor_id"):
        diff = g["loop_speed"] - g["probe_speed"]
        rows.append({"sensor_id": sid, "city": g["city"].iloc[0], "minutes": len(g),
                     "loop_mean": g["loop_speed"].mean(), "probe_mean": g["probe_speed"].mean(),
                     "bias": diff.mean(), "mae": diff.abs().mean(),
                     "corr": g["loop_speed"].corr(g["probe_speed"])})
    return pd.DataFrame(rows).round(3)


def build(data_dir=io_utils.DATA):
    d = Path(data_dir)
    net = models.RoadNetwork.from_csv(d)
    return reconcile(io_utils.load_loops(d), io_utils.load_probes(d),
                     io_utils.read_csv(d / "sensors.csv"), io_utils.read_csv(d / "links.csv"),
                     io_utils.load_weather(d), io_utils.load_incidents(d), net)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    table, repair = build()
    print("reconciled:", table.shape, "| NaN speeds:", int(table["speed_kmh"].isna().sum()))
    print("incident minutes:", int(table["incident"].sum()), "| spillback share:",
          round(table["spillback"].mean(), 3))
    print(repair.head())

    five = to_5min(table)
    wide = speed_matrix(five)
    back = to_long(wide)
    print("5-min:", five.shape, "| pivot:", wide.shape, "| melt back:", back.shape)
    print(city_hour_summary(table).head())

    report = discrepancy(table)
    print(report)
    print("mean bias:", round(report["bias"].mean(), 2), "| mean MAE:", round(report["mae"].mean(), 2))

    with open(io_utils.DATA / "reconciled.csv", "w", newline="") as f:
        table.to_csv(f, index=False)
    print("saved data/reconciled.csv")
