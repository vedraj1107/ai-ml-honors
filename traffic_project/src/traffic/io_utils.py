from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "outputs"


def read_csv(path, **kwargs):
    with open(path, newline="") as f:
        return pd.read_csv(f, **kwargs)


def read_parquet(path, columns=None):
    with open(path, "rb") as f:
        return pd.read_parquet(f, columns=columns)


def load_loops(data_dir=DATA):
    return read_parquet(Path(data_dir) / "loop_counts.parquet")


def load_probes(data_dir=DATA):
    return read_parquet(Path(data_dir) / "probe_gps.parquet")


def load_weather(data_dir=DATA):
    return read_csv(Path(data_dir) / "weather.csv", parse_dates=["timestamp"])


def load_incidents(data_dir=DATA):
    return read_csv(Path(data_dir) / "incidents.csv", parse_dates=["start"])


if __name__ == "__main__":
    print("loops:", load_loops().shape, "| probes:", load_probes().shape)
    print("weather:", load_weather().shape, "| incidents:", load_incidents().shape)
