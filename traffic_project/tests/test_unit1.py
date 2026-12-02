import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traffic import io_utils, models, wrangling  # noqa: E402


@pytest.fixture(scope="module")
def net():
    return models.RoadNetwork.from_csv()


@pytest.fixture(scope="module")
def small_table(net):
    # two sensors, first day only, so the chain runs in a few seconds
    d = io_utils.DATA
    ids = ["S001", "S007"]
    loops = io_utils.load_loops(d)
    loops = loops.assign(timestamp=pd.to_datetime(loops["timestamp"]))
    loops = loops[loops["sensor_id"].isin(ids)]
    cutoff = loops["timestamp"].min() + pd.Timedelta(days=1)
    loops = loops[loops["timestamp"] < cutoff]
    probes = io_utils.load_probes(d)
    probes = probes.assign(timestamp=pd.to_datetime(probes["timestamp"]))
    probes = probes[probes["timestamp"] < cutoff]
    sensors = io_utils.read_csv(d / "sensors.csv")
    sensors = sensors[sensors["sensor_id"].isin(ids)]
    links = io_utils.read_csv(d / "links.csv")
    table, repair = wrangling.reconcile(loops, probes, sensors, links, io_utils.load_weather(d),
                                        io_utils.load_incidents(d), net)
    return table, repair


def test_factory_counts(net):
    assert len(net.links) == 18
    assert len(net.intersections) == 21
    assert len(net.sensors) == 18
    assert all(link.sensor is not None for link in net.links.values())


def test_dropout_repaired(net):
    sensor = net.sensors["S001"]
    n = 300
    df = pd.DataFrame({"count": 20.0 + np.arange(n) % 5, "speed_kmh": 30.0 + np.arange(n) % 10})
    df.loc[100:139, "count"] = 0
    df.loc[10, "count"] = np.nan
    df.loc[20, "count"] = -1
    fixed, rec = models.handle_dropout(sensor, df)
    assert rec["dropout_error"]
    assert rec["bad_rows"] == 42
    assert fixed["repaired"].sum() == 42
    assert (fixed["count"] > 0).all()


def test_chain_no_nan_speeds(small_table):
    table, repair = small_table
    assert len(table) > 2000
    assert table["speed_kmh"].notna().all()
    assert (table["count"] >= 0).all()
    assert set(table["sensor_id"]) == {"S001", "S007"}
    assert len(repair) == 2
