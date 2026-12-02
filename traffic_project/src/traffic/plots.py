from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "data", ROOT / "outputs"
GREY, BLUE, RED = "#555555", "#2a6fbb", "#c8442f"


def load_speed():
    loops = pd.read_csv(DATA / "clean_loops.csv", parse_dates=["timestamp"])
    wide = loops.pivot(index="timestamp", columns="sensor_id", values="speed_kmh")
    return wide.interpolate(limit_direction="both")


def arterial(links, sensors, city):
    g = links[links.city == city].sort_values("link_id")
    ids = sensors.set_index("link_id").sensor_id.loc[g.link_id].tolist()
    length = g.length_m.to_numpy()
    edges = np.cumsum(length)
    return ids, (edges - length / 2) / 1000, edges[:-1] / 1000      # sensors sit at link midpoints


def pick_day(index):
    days = index[index.dayofweek < 5].normalize().unique()
    return days[1] if len(days) > 1 else days[0]


def plot_contours(speed, links, sensors, path):
    cities = sorted(links.city.unique())
    day = pick_day(speed.index)
    fig, axes = plt.subplots(1, len(cities), figsize=(5 * len(cities), 5.5), sharey=True, constrained_layout=True)
    for ax, city in zip(axes, cities):
        ids, x, signals = arterial(links, sensors, city)
        z = speed[ids].loc[day:day + pd.Timedelta(hours=23, minutes=59)]
        hours = (z.index - day).total_seconds().to_numpy() / 3600
        cs = ax.contourf(x, hours, z.to_numpy(), levels=np.linspace(0, 50, 11), cmap="RdYlGn", extend="both")
        for s in signals:
            ax.axvline(s, color="black", lw=0.6, ls=":")
        ax.set_title(city)
        ax.set_xlabel("distance along arterial (km)")
    axes[0].set_ylabel("hour of day")
    axes[0].set_yticks(range(0, 25, 4))
    fig.colorbar(cs, ax=axes, label="speed (km/h)", shrink=0.9)
    fig.suptitle(f"Space-time speed, {day:%A %d %b %Y} (dotted lines: signals)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_diagnostics(path):
    peak = pd.read_csv(OUT / "ctm_peak.csv")
    timing = pd.read_csv(OUT / "signal_timing.csv", parse_dates=["period_start"])
    bench = pd.concat([pd.read_csv(OUT / "bench_unit3.csv"), pd.read_csv(OUT / "bench_unit4.csv")], ignore_index=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    for a, name, label in ((ax[0, 0], "density", "mean density (veh/km)"), (ax[0, 1], "speed", "mean speed (km/h)")):
        a.plot(peak.minute, peak[f"{name}_obs"], color=GREY, label="observed")
        a.plot(peak.minute, peak[f"{name}_sim"], color=BLUE, label="CTM")
        a.set_xlabel("minutes after 08:00")
        a.set_ylabel(label)
        a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax[0, 0].set_title("CTM vs observed density, morning peak")
    ax[0, 1].set_title("CTM vs observed speed, morning peak")

    by_hour = timing.groupby(timing.period_start.dt.hour)[["delay_fixed", "delay_webster"]].mean()
    for col, color, label in (("delay_fixed", GREY, "fixed 55/45"), ("delay_webster", RED, "Webster")):
        ax[1, 0].plot(by_hour.index, by_hour[col], color=color, label=label)
    ax[1, 0].set(title="Average delay by hour of day", xlabel="hour", ylabel="delay (s/veh)")
    ax[1, 0].legend()

    x = np.arange(len(bench))
    ax[1, 1].bar(x - 0.2, bench.baseline_ms, 0.4, color=GREY, label="baseline")
    ax[1, 1].bar(x + 0.2, bench.fast_ms, 0.4, color=BLUE, label="Numba")
    for i, r in bench.iterrows():
        ax[1, 1].text(i, r.baseline_ms * 1.3, f"{r.baseline_ms / r.fast_ms:.0f}x", ha="center")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_ylim(bench.fast_ms.min() / 3, bench.baseline_ms.max() * 8)
    ax[1, 1].set_xticks(x, [n.replace(" ", "\n", 1) for n in bench.name])
    ax[1, 1].set(title="Benchmarks (ms, log scale)", ylabel="time (ms)")
    ax[1, 1].legend(loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sns.set_theme(style="whitegrid", context="notebook")
    links = pd.read_csv(DATA / "links.csv")
    sensors = pd.read_csv(DATA / "sensors.csv")
    OUT.mkdir(exist_ok=True)
    plot_contours(load_speed(), links, sensors, OUT / "contours.png")
    print("saved", OUT / "contours.png")
    plot_diagnostics(OUT / "diagnostics.png")
    print("saved", OUT / "diagnostics.png")