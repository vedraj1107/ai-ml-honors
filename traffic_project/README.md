# Urban Traffic Flow, Signal Phase Optimization and Congestion Forecaster

Assignment 46, Advanced Python for ML (25CS03HT0301), RBU Nagpur.

The project works on synthetic traffic data for three cities (Nagpur, Pune, Indore). Each city has one arterial road with 7 intersections and 6 links, so 18 links and 18 loop detectors in total, 7 days at 1-minute resolution. There is one part per unit: an OOP road network with pandas wrangling (I), statsmodels and scikit-learn models (II), a Cell Transmission Model with a Numba ufunc (III), HDF5 storage, a Webster signal optimizer and contour plots (IV), and a PySpark + PyTorch pipeline that forecasts speed 30 minutes ahead (V).

## Setup

- Python 3.10 or newer (I ran everything on Python 3.12, Windows, CPU only).
- Java 17, Spark needs it. Check with `java -version`. If Spark complains, set `JAVA_HOME`.
- Packages:

```
pip install -r requirements.txt
pip install -e .
```

## How to run

```
python run_all.py                  # everything, in order
python run_all.py --skip-generate  # data/ already exists
pytest -q                          # all tests
```

Unit V by hand:

```
python scripts/build_wheel.py      # builds dist/*.whl, installs it, prints traffic_audit.__file__
python src/traffic/spark_etl.py    # writes data/link_5min.parquet, outputs/catalyst_plan.txt, outputs/spark_audit.json
python src/traffic/dl_model.py     # writes outputs/stgcn.pt, outputs/forecast_curve.png, outputs/dl_metrics.json
```

`run_all.py` runs each script as its own process and prints the time of every step. If a script file is missing it prints SKIPPED and carries on. Seeds are fixed.

The data files in `data/` and most files in `outputs/` are not in the repo (they are big). `run_all.py` creates them.

## Folder layout

```
src/traffic/      models, io_utils, wrangling, stats_models, vectorized, storage, plots, spark_etl, dl_model
traffic_audit/    small package, built into a wheel (audit.py, geohash.py)
scripts/          generate_data.py, make_clean.py, build_wheel.py
tests/            test_unit1.py ... test_unit5.py
```

## Unit V in short

**traffic_audit wheel.** `geohash.encode` plus audit helpers (`null_count`, `negative_count`, `stuck_zero_runs`, `join_match_rate`, `row_count`, `audit_counts`). No dependencies. `scripts/build_wheel.py` runs `python -m build --wheel`, installs the wheel with `--force-reinstall` and then imports it from a temp folder to show that the file is in site-packages. `spark_etl.py` also calls `spark.sparkContext.addPyFile(<wheel>)` so the geohash UDF works inside the Spark workers.

**Spark ETL.**
1. Explicit `StructType` schemas, both Parquet files read with Spark (pandas writes nanosecond timestamps that Spark 3 cannot read, so they are cast with pyarrow first).
2. Cleaning: -1 codes, negatives and NaN become null. Zero runs of 30 minutes or more in the daytime are flagged as stuck and set to null. Nulls are filled with the mean of the same sensor and hour of day.
3. Geohash precision 6 for probes and sensors (UDF that calls `traffic_audit.geohash.encode`), join on city + geohash, then keep pings closer than 150 m (haversine). The nearest sensor wins.
4. Link-level 5-minute table: probe speed, loop flow (veh/h), occupancy, max queue_m. Missing speeds are forward filled per link, and a window function gives a rolling average.
5. One RDD job: `map` + `reduceByKey` for pings per city.
6. `explain(True)` of the main pipeline goes to `outputs/catalyst_plan.txt` with a few lines of commentary on top.

Limit: a ping that is close to a sensor but in the neighbouring geohash cell is not matched, because I do not check the 8 neighbour cells. About 12% of the pings are not matched (see the table below).

**Spatio-temporal network.** Tensor (time, 18 nodes, 5 features: speed, flow, occupancy, sin and cos of time of day). Adjacency: two links are connected if they share an intersection in the same city, plus self loops, normalised as D^-1/2 A D^-1/2. Each block does a graph conv (`A_hat X W`) and then a temporal Conv1d. Input is the past 12 steps (1 hour), output is the next 6 steps (30 minutes) of speed. The split is by time (train, then validation, then test), mean and std are fitted on the train part only, early stopping on the validation MAE. Baseline: last value.

## Assumptions

- Cross-street flow for Webster is not measured, so `cross_flow = cross_ratio * arterial flow`.
- Queue spillback means `queue_m > 0.8 * link length`.
- Congestion class from `v / vf`: free above 0.7, moderate 0.4 to 0.7, heavy below 0.4.

## Rubric to code map

| Rubric line | File | Function / class |
|---|---|---|
| A: ABC with abstract method, LoopSensor subclass, RoadNetwork with adjacency matrix | src/traffic/models.py | `NetworkElement(ABC)`, `LoopSensor`, `ArterialLink`, `Intersection`, `RoadNetwork.adjacency` |
| A: factory from the CSV files | src/traffic/models.py | `RoadNetwork.from_csv`, `build_network` |
| A: custom exceptions and repair handler | src/traffic/models.py | `DetectorDropoutError`, `NetworkConfigError`, `handle_dropout`, `repair_counts`, `repair_network` |
| A: file reading (CSV, Parquet) | src/traffic/io_utils.py | `read_csv`, `read_parquet`, `load_loops`, `load_probes`, `load_weather`, `load_incidents` |
| A: pandas joins, reshape, groupby, method chain (loops vs probes) | src/traffic/wrangling.py | `match_probes`, `probe_agg`, `reconcile`, `to_5min`, `discrepancy` |
| B: Patsy harmonics, weather interaction, Treatment and Sum contrasts | src/traffic/stats_models.py | `design`, `show_contrasts` |
| B: OLS with Breusch-Pagan, Durbin-Watson, VIF, residual plot | src/traffic/stats_models.py | `fit_ols`, `diagnostics`, `vif_table`, `plot_residuals` |
| B: sklearn classifier (Pipeline, ColumnTransformer, TimeSeriesSplit, class_weight) | src/traffic/stats_models.py | `build_classifier`, `run_classifier` |
| C: strided windows, `np.shares_memory` | src/traffic/vectorized.py | `windows_as_strided` |
| C: `reduceat`, `multiply.outer`, `add.accumulate` | src/traffic/vectorized.py | `ufunc_demo` |
| C: broadcasting over cells x cities x parameter sets | src/traffic/vectorized.py | `fd_all_sets` |
| C: Numba `@vectorize` fundamental diagram + benchmark | src/traffic/vectorized.py | `fd_nb`, `fd_numpy`, `bench_ufunc` |
| C: CTM (sending, receiving, signal, three cities at once), error vs observed | src/traffic/vectorized.py | `ctm`, `sending`, `receiving`, `green_share`, `sim_vs_obs`, `errors` |
| D: structured dtype | src/traffic/storage.py | `READING` |
| D: chunked gzip HDF5, slice read | src/traffic/storage.py | `write_h5`, `read_h5_slice` |
| D: memmap with chunked out-of-core mean | src/traffic/storage.py | `write_memmap`, `chunked_mean_speed` |
| D: `@njit(parallel=True)` Webster, fixed 55/45 plan comparison, benchmark | src/traffic/storage.py | `webster`, `run_plans`, `delay`, `bench_webster` |
| D: space-time contour figure | src/traffic/plots.py | `plot_contours` |
| E: Spark local, explicit schema, read Parquet, clean, 5-min aggregate, window, RDD op | src/traffic/spark_etl.py | `start_spark`, `LOOP_SCHEMA`, `clean_loops`, `loops_5min`, `probes_5min`, `build_link5`, `run` (reduceByKey) |
| E: geohash UDF join at precision 6, refine below 150 m, link-level table | src/traffic/spark_etl.py | `make_geohash_udf`, `match_probes`, `build_link5` |
| E: wheel with audit + geohash, built, installed, `addPyFile` | traffic_audit/, scripts/build_wheel.py, src/traffic/spark_etl.py | `audit_counts`, `geohash_encode`, `build_wheel`, `start_spark` |
| E: `explain(True)` to outputs/catalyst_plan.txt with commentary | src/traffic/spark_etl.py | `save_plan` |
| E: PyTorch spatio-temporal graph net, MAE per horizon vs baseline | src/traffic/dl_model.py | `build_adjacency`, `STBlock`, `STGCN`, `train`, `mae_by_horizon`, `run` |
| Tests | tests/ | `test_unit1.py` to `test_unit5.py` |
| README, `run_all.py`, fixed seeds | README.md, run_all.py | `main`, `set_seed` |

## Benchmarks

All numbers are from one run of `python run_all.py` on my laptop (Windows, CPU only). They come from `outputs/spark_audit.json`, `outputs/dl_metrics.json`, `outputs/bench_unit3.csv` and `outputs/bench_unit4.csv`.

Unit V, Spark ETL (65.3 s):

| Measurement | Value |
|---|---|
| loop_counts rows / probe_gps rows | 181,440 / 272,695 |
| rows in link_5min | 36,288 (18 links) |
| raw loop dirt: nulls / negatives / stuck-zero rows | 721 / 362 / 577 (in 10 runs) |
| after cleaning: nulls / negatives / stuck-zero rows | 0 / 0 / 0 |
| pings matched to a sensor (geohash join, then below 150 m) | 88.1% |
| sensors that received at least one ping | 18 of 18 |
| pings per city (RDD reduceByKey) | Nagpur 90,759, Pune 90,845, Indore 91,091 |

Unit V, ST-GCN (48.6 s for training and evaluation). Test MAE in km/h:

| Horizon | ST-GCN | Last value |
|---|---|---|
| 5 min | 2.277 | 2.569 |
| 10 min | 2.570 | 3.056 |
| 15 min | 2.772 | 3.490 |
| 20 min | 2.986 | 4.003 |
| 25 min | 3.166 | 4.488 |
| 30 min | 3.319 | 4.940 |
| mean | 2.848 | 3.758 |

The ST-GCN is better than last value at every horizon, and the gap grows with the horizon.

Units III and IV:

| Measurement | Baseline | Fast version |
|---|---|---|
| Fundamental diagram on 5M points: NumPy vs Numba `@vectorize` | 91.18 ms | 15.90 ms (5.7x faster) |
| Webster optimizer: baseline vs `@njit(parallel=True)` | 44.68 ms | 0.084 ms (about 530x faster) |
| Tensor on disk: raw float32 (`tensor.dat`) vs gzip HDF5 (`sensors.h5`) | 2.90 MB | 1.05 MB (2.8x smaller) |

## Outputs in the repo

`outputs/contours.png` (space-time speed contours, one panel per city) and `outputs/diagnostics.png`. Everything else in `outputs/` is created by `run_all.py`.
