import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

try:
    from traffic import io_utils, wrangling
except ImportError:
    try:
        from src.traffic import io_utils, wrangling
    except ImportError:
        import io_utils
        import wrangling

H1 = "2*np.pi*hour/24"
H2 = "4*np.pi*hour/24"
HARMONICS = f"np.sin({H1}) + np.cos({H1}) + np.sin({H2}) + np.cos({H2})"
FORMULA = (f"np.log1p(queue_m) ~ {HARMONICS} + C(weather) * (np.sin({H1}) + np.cos({H1}))"
           " + rain_mm + incident + occupancy_pct")

NUM = ["count", "occupancy_pct", "queue_m", "rain_mm", "incident", "hour", "lanes", "length_m"]
CAT = ["weather", "city"]
CLASSES = ["free", "moderate", "heavy"]


def load_data():
    path = io_utils.DATA / "reconciled.csv"
    if path.exists():
        table = io_utils.read_csv(path, parse_dates=["timestamp"])
    else:
        table, _ = wrangling.build()
    links = io_utils.read_csv(io_utils.DATA / "links.csv")[["link_id", "length_m", "lanes", "vf_kmh"]]
    five = wrangling.to_5min(table).merge(links, on="link_id")
    five["hour"] = five["timestamp"].dt.hour + five["timestamp"].dt.minute / 60
    return table, five.sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)


def design(df):
    return patsy.dmatrices(FORMULA, df, return_type="dataframe")


def show_contrasts(df):
    levels = df[["weather"]].drop_duplicates().sort_values("weather")
    for name in ("Treatment", "Sum"):
        m = patsy.dmatrix(f"C(weather, {name})", levels, return_type="dataframe")
        m.index = levels["weather"].to_numpy()
        print(f"{name} coding:")
        print(m)


def fit_ols(y, X):
    return sm.OLS(y, X).fit()


def diagnostics(model, X):
    bp = het_breuschpagan(model.resid, X)
    return {"r2": model.rsquared, "adj_r2": model.rsquared_adj,
            "bp_lm_pvalue": bp[1], "bp_f_pvalue": bp[3],
            "durbin_watson": durbin_watson(model.resid)}


def vif_table(X):
    vals = [variance_inflation_factor(X.to_numpy(), i) for i in range(X.shape[1])]
    return pd.Series(vals, index=X.columns).drop("Intercept").round(2)


def plot_residuals(model, path):
    pick = np.random.default_rng(0).choice(len(model.resid), size=min(5000, len(model.resid)), replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(model.fittedvalues.iloc[pick], model.resid.iloc[pick], s=4, alpha=0.4)
    ax[0].axhline(0, color="red", lw=1)
    ax[0].set_xlabel("fitted log1p(queue_m)")
    ax[0].set_ylabel("residual")
    ax[1].hist(model.resid, bins=50)
    ax[1].set_xlabel("residual")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def congestion_class(ratio):
    return np.select([ratio < 0.4, ratio <= 0.7], ["heavy", "moderate"], default="free")


def make_target(df):
    # label comes from probe speed only, features are loop and weather columns
    d = df.dropna(subset=["probe_speed"]).sort_values("timestamp").reset_index(drop=True)
    ratio = (d["probe_speed"] / d["vf_kmh"]).to_numpy()
    return d, pd.Series(congestion_class(ratio), index=d.index, name="congestion")


def build_classifier():
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    model = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                   class_weight="balanced", n_jobs=-1, random_state=0)
    return Pipeline([("prep", prep), ("model", model)])


def run_classifier(df):
    d, y = make_target(df)
    X = d[NUM + CAT]
    cut = int(len(d) * 0.8)  # last 20% of the time axis is the test set
    pipe = build_classifier()
    cv = cross_val_score(pipe, X.iloc[:cut], y.iloc[:cut], cv=TimeSeriesSplit(n_splits=4), scoring="f1_macro")
    pipe.fit(X.iloc[:cut], y.iloc[:cut])
    pred = pipe.predict(X.iloc[cut:])
    report = classification_report(y.iloc[cut:], pred, labels=CLASSES, zero_division=0, output_dict=True)
    cm = confusion_matrix(y.iloc[cut:], pred, labels=CLASSES)
    return y, report, cm, cv


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    io_utils.OUT.mkdir(exist_ok=True)
    table, five = load_data()
    print("5-min data:", five.shape)

    y, X = design(five)
    print("design matrix:", X.shape)
    print(X.iloc[:5, :6].round(3))
    show_contrasts(five)

    model = fit_ols(y, X)
    print({k: round(float(v), 4) for k, v in diagnostics(model, X).items()})
    print(vif_table(X))
    plot_residuals(model, io_utils.OUT / "ols_residuals.png")

    labels, report, cm, cv = run_classifier(five)
    print(labels.value_counts().to_dict())
    print("TimeSeriesSplit macro F1:", cv.round(3))
    print(pd.DataFrame(report).T.round(3))
    print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
    print("F1 per class:", {c: round(report[c]["f1-score"], 3) for c in CLASSES})