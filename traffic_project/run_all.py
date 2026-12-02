import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "traffic"

# (label, script path relative to repo root)
STEPS = [
    ("generate data", "scripts/generate_data.py"),
    ("clean loops", "scripts/make_clean.py"),
    ("unit1 models", "src/traffic/models.py"),
    ("unit1 io_utils", "src/traffic/io_utils.py"),
    ("unit1 wrangling", "src/traffic/wrangling.py"),
    ("unit2 stats_models", "src/traffic/stats_models.py"),
    ("unit3 vectorized", "src/traffic/vectorized.py"),
    ("unit4 storage", "src/traffic/storage.py"),
    ("unit4 plots", "src/traffic/plots.py"),
    ("build wheel", "scripts/build_wheel.py"),
    ("unit5 spark etl", "src/traffic/spark_etl.py"),
    ("unit5 dl model", "src/traffic/dl_model.py"),
]


def make_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = "0"
    return env


def run_step(label, rel, env):
    path = ROOT / rel
    if not path.exists():
        print(f"\n--- {label}: SKIPPED, {rel} not found ---")
        return "skipped", 0.0
    print(f"\n--- {label}: python {rel} ---")
    t0 = time.time()
    code = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env).returncode
    secs = time.time() - t0
    if code != 0:
        print(f"--- {label}: FAILED (exit code {code}) ---")
        return "failed", secs
    return "ok", secs


def show_results():
    audit = ROOT / "outputs" / "spark_audit.json"
    metrics = ROOT / "outputs" / "dl_metrics.json"
    if audit.exists():
        a = json.loads(audit.read_text())
        print("\nSpark audit rows:", a["rows"])
        print("geohash match rate:", round(a["geohash_match_rate"], 3),
              "| within 150 m:", round(a["within_150m_match_rate"], 3))
    if metrics.exists():
        m = json.loads(metrics.read_text())
        print("\nMean test MAE (km/h) over 6 horizons")
        for name in ("STGCN", "last value"):
            print(f"  {name:13s} {sum(m[name]) / len(m[name]):.3f}")


def main():
    skip_generate = "--skip-generate" in sys.argv
    env = make_env()
    results = []
    t_all = time.time()
    for label, rel in STEPS:
        if skip_generate and label == "generate data":
            print(f"\n--- {label}: skipped by --skip-generate ---")
            results.append((label, "skipped", 0.0))
            continue
        status, secs = run_step(label, rel, env)
        results.append((label, status, secs))

    print("\nSummary")
    for label, status, secs in results:
        print(f"  {label:20s} {status:8s} {secs:7.1f} s")
    print(f"  {'total':20s} {'':8s} {time.time() - t_all:7.1f} s")
    show_results()
    if any(status == "failed" for _, status, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()