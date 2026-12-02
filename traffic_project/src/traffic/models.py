from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"

NODE_COLS = ["intersection_id", "city", "name", "lat", "lon", "cross_lanes", "cross_ratio"]
LINK_COLS = ["link_id", "city", "from_int", "to_int", "length_m", "lanes",
             "vf_kmh", "w_kmh", "kj", "demand_scale"]
SENSOR_COLS = ["sensor_id", "link_id", "city", "lat", "lon"]


class DetectorDropoutError(Exception):
    def __init__(self, sensor_id, share, window):
        super().__init__(f"sensor {sensor_id}: {share:.0%} bad readings in a {window}-min window")
        self.sensor_id = sensor_id
        self.share = share


class NetworkConfigError(Exception):
    pass


def bad_mask(counts, stuck_min=30):
    # NaN, the -1 error code, and zero runs of at least stuck_min minutes
    s = pd.Series(counts).reset_index(drop=True).astype(float)
    zero = s == 0
    run = zero.ne(zero.shift(fill_value=False)).cumsum()
    stuck = zero & (zero.groupby(run).transform("sum") >= stuck_min)
    return (s.isna() | (s == -1) | stuck).to_numpy()


def worst_window_share(mask, window):
    w = min(window, len(mask))
    if w == 0:
        return 0.0
    return float(pd.Series(mask).astype(float).rolling(w).mean().max())


class NetworkElement(ABC):
    @abstractmethod
    def describe(self):
        """One line text for printing."""


class LoopSensor(NetworkElement):
    def __init__(self, sensor_id, link_id, city, lat, lon):
        self.sensor_id = sensor_id
        self.link_id = link_id
        self.city = city
        self.lat = lat
        self.lon = lon

    def describe(self):
        return f"sensor {self.sensor_id} on link {self.link_id} ({self.city})"

    def validate(self, counts, window=60, threshold=0.3):
        share = worst_window_share(bad_mask(counts), window)
        if share > threshold:
            raise DetectorDropoutError(self.sensor_id, share, window)
        return share


class ArterialLink(NetworkElement):
    def __init__(self, link_id, city, from_int, to_int, length_m, lanes,
                 vf_kmh, w_kmh, kj, demand_scale):
        if length_m <= 0 or lanes <= 0:
            raise NetworkConfigError(f"link {link_id}: length and lanes must be positive")
        self.link_id = link_id
        self.city = city
        self.from_int = from_int
        self.to_int = to_int
        self.length_m = length_m
        self.lanes = lanes
        self.vf_kmh = vf_kmh
        self.w_kmh = w_kmh
        self.kj = kj
        self.demand_scale = demand_scale
        self.sensor = None

    def describe(self):
        return f"link {self.link_id} {self.from_int}->{self.to_int}, {self.length_m:.0f} m, {self.lanes} lanes"

    def qmax_per_lane(self):
        return self.vf_kmh * self.w_kmh * self.kj / (self.vf_kmh + self.w_kmh)

    def capacity_vph(self):
        return self.qmax_per_lane() * self.lanes

    def spillback_limit_m(self):
        return 0.8 * self.length_m

    def is_spillback(self, queue_m):
        return np.asarray(queue_m) > self.spillback_limit_m()

    def validate(self, counts, window=60, threshold=0.3):
        if self.sensor is None:
            raise NetworkConfigError(f"link {self.link_id} has no loop sensor")
        return self.sensor.validate(counts, window, threshold)


class Intersection(NetworkElement):
    def __init__(self, intersection_id, city, name, lat, lon, cross_lanes, cross_ratio):
        self.intersection_id = intersection_id
        self.city = city
        self.name = name
        self.lat = lat
        self.lon = lon
        self.cross_lanes = cross_lanes
        self.cross_ratio = cross_ratio
        self.link_ids = []

    def describe(self):
        return f"intersection {self.intersection_id} {self.name} ({self.city}), {len(self.link_ids)} links"

    def cross_flow(self, arterial_flow):
        # cross street flow is not measured, assumed proportional to arterial flow
        return self.cross_ratio * arterial_flow

    def cross_y(self, arterial_flow, sat_flow=1800):
        return self.cross_flow(arterial_flow) / (sat_flow * self.cross_lanes)


class RoadNetwork:
    def __init__(self, intersections, links, sensors):
        self.intersections = {i.intersection_id: i for i in intersections}
        self.links = {k.link_id: k for k in links}
        self.sensors = {s.sensor_id: s for s in sensors}
        self._connect()

    def _connect(self):
        for link in self.links.values():
            for end in (link.from_int, link.to_int):
                node = self.intersections.get(end)
                if node is None:
                    raise NetworkConfigError(f"link {link.link_id}: unknown intersection {end}")
                if node.city != link.city:
                    raise NetworkConfigError(f"link {link.link_id} and intersection {end} are in different cities")
                node.link_ids.append(link.link_id)
        for s in self.sensors.values():
            link = self.links.get(s.link_id)
            if link is None:
                raise NetworkConfigError(f"sensor {s.sensor_id}: unknown link {s.link_id}")
            if link.sensor is not None:
                raise NetworkConfigError(f"link {s.link_id} has two sensors")
            link.sensor = s
        lonely = [k for k, link in self.links.items() if link.sensor is None]
        if lonely:
            raise NetworkConfigError(f"links without a sensor: {lonely}")

    @property
    def link_ids(self):
        return sorted(self.links)

    @classmethod
    def from_csv(cls, data_dir=DATA):
        d = Path(data_dir)
        nodes = [Intersection(**r) for r in read_rows(d / "intersections.csv", NODE_COLS)]
        links = [ArterialLink(**r) for r in read_rows(d / "links.csv", LINK_COLS)]
        sensors = [LoopSensor(**r) for r in read_rows(d / "sensors.csv", SENSOR_COLS)]
        return cls(nodes, links, sensors)

    def adjacency(self):
        # 1 where two links meet at the same intersection, no self loops
        ids = self.link_ids
        pos = {k: i for i, k in enumerate(ids)}
        adj = np.zeros((len(ids), len(ids)), dtype=int)
        for node in self.intersections.values():
            for p in node.link_ids:
                for q in node.link_ids:
                    if p != q:
                        adj[pos[p], pos[q]] = 1
        return adj


def build_network(data_dir=DATA):
    return RoadNetwork.from_csv(data_dir)


def read_rows(path, cols):
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise NetworkConfigError(f"{Path(path).name} lacks columns {missing}")
    return df[cols].to_dict("records")


def gap_length(bad):
    run = bad.ne(bad.shift(fill_value=False)).cumsum()
    return bad.groupby(run).transform("sum")


def repair_counts(df):
    # bad readings (NaN, -1, long zero run) become NaN, then linear interpolation fills them
    raw = df["count"].astype(float)
    bad = pd.Series(bad_mask(raw), index=df.index)
    filled = raw.mask(bad).interpolate(limit_direction="both")
    fixed = df.assign(count=filled.fillna(0).round().astype(int), repaired=bad)
    rec = {
        "bad_rows": int(bad.sum()),
        "bad_share": round(float(bad.mean()), 4),
        "longest_gap_min": int(gap_length(bad).max()),
    }
    return fixed, rec


def handle_dropout(sensor, df, window=60, threshold=0.3):
    # validate() raises DetectorDropoutError; we catch it, note it, and repair anyway
    dropout = False
    try:
        sensor.validate(df["count"], window, threshold)
    except DetectorDropoutError as err:
        dropout = True
        print("dropout:", err)
    fixed, rec = repair_counts(df)
    rec["sensor_id"] = sensor.sensor_id
    rec["dropout_error"] = dropout
    return fixed, rec


def repair_network(net, loops, window=60, threshold=0.3):
    parts, records = [], []
    for sid, df in loops.sort_values("timestamp").groupby("sensor_id"):
        sensor = net.sensors.get(sid)
        if sensor is None:
            raise NetworkConfigError(f"unknown sensor {sid}")
        fixed, rec = handle_dropout(sensor, df.reset_index(drop=True), window, threshold)
        parts.append(fixed)
        records.append(rec)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(records)


if __name__ == "__main__":
    net = RoadNetwork.from_csv()
    print(len(net.links), "links,", len(net.intersections), "intersections,", len(net.sensors), "sensors")
    adj = net.adjacency()
    print("adjacency symmetric:", bool((adj == adj.T).all()), "| edges:", int(adj.sum() // 2))
    print(net.links[1].describe(), "| capacity", net.links[1].capacity_vph(), "veh/h")

    loops = pd.read_parquet(DATA / "loop_counts.parquet")
    speeds = pd.read_csv(DATA / "clean_loops.csv", usecols=["timestamp", "sensor_id", "speed_kmh"],
                         parse_dates=["timestamp"])
    one = (loops[loops.sensor_id == "S001"]
           .merge(speeds, on=["timestamp", "sensor_id"], how="left")
           .sort_values("timestamp").reset_index(drop=True))
    fixed, rec = handle_dropout(net.sensors["S001"], one)
    print(rec)
    print("negative or NaN counts left:", int((fixed["count"] < 0).sum() + fixed["count"].isna().sum()))