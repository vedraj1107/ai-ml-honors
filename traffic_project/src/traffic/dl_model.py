import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

T_IN, T_OUT, N_FEAT, SLOTS = 12, 6, 5, 288
FEATS = ["speed_kmh", "flow", "occupancy"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_adjacency(links):
    # 1 if two links share an intersection in the same city, plus self loops
    links = links.sort_values("link_id").reset_index(drop=True)
    n = len(links)
    A = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i == j or links.city[i] != links.city[j]:
                continue
            ends_i = {links.from_int[i], links.to_int[i]}
            ends_j = {links.from_int[j], links.to_int[j]}
            if ends_i & ends_j:
                A[i, j] = 1
    d = A.sum(axis=1)
    return A / np.sqrt(np.outer(d, d))


def load_tensor(link_ids):
    df = pd.read_parquet(DATA / "link_5min.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tz is not None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)
    times = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="5min")
    cols = []
    for c in FEATS:
        wide = df.pivot_table(index="timestamp", columns="link_id", values=c)
        wide = wide.reindex(index=times, columns=link_ids)
        cols.append(wide.interpolate(limit_direction="both").fillna(0).to_numpy())
    slots = (times.hour * 60 + times.minute) // 5
    angle = 2 * np.pi * np.asarray(slots) / SLOTS
    shape = cols[0].shape
    cols.append(np.broadcast_to(np.sin(angle)[:, None], shape))
    cols.append(np.broadcast_to(np.cos(angle)[:, None], shape))
    X = np.stack(cols, axis=-1)
    return X, times, np.asarray(slots)


def fit_norm(X_train):
    # sin/cos are already in [-1, 1], so only the first 3 features are scaled
    mean, std = np.zeros(N_FEAT), np.ones(N_FEAT)
    mean[:3] = X_train[:, :, :3].mean(axis=(0, 1))
    std[:3] = X_train[:, :, :3].std(axis=(0, 1)) + 1e-6
    return mean, std


def make_windows(X, slots, lo, hi):
    starts = np.arange(lo, hi - T_IN - T_OUT + 1)
    x = np.stack([X[s:s + T_IN] for s in starts])
    y = np.stack([X[s + T_IN:s + T_IN + T_OUT, :, 0].T for s in starts])
    tslots = np.stack([slots[s + T_IN:s + T_IN + T_OUT] for s in starts])
    return starts, torch.from_numpy(x), torch.from_numpy(y), tslots


class STBlock(nn.Module):
    def __init__(self, c_in, c_out, A_hat):
        super().__init__()
        self.register_buffer("A", A_hat)
        self.lin = nn.Linear(c_in, c_out)
        self.tconv = nn.Conv1d(c_out, c_out, kernel_size=3, padding=1)

    def forward(self, x):
        # x: (batch, time, nodes, channels)
        h = torch.einsum("nm,btmc->btnc", self.A, x)
        h = torch.relu(self.lin(h))
        b, t, n, c = h.shape
        h = h.permute(0, 2, 3, 1).reshape(b * n, c, t)
        h = torch.relu(self.tconv(h))
        return h.reshape(b, n, c, t).permute(0, 3, 1, 2)


class STGCN(nn.Module):
    def __init__(self, A_hat, hidden=32):
        super().__init__()
        self.b1 = STBlock(N_FEAT, hidden, A_hat)
        self.b2 = STBlock(hidden, hidden, A_hat)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(T_IN * hidden, T_OUT)

    def forward(self, x):
        h = self.b2(self.b1(x))
        b, t, n, c = h.shape
        h = self.drop(h.permute(0, 2, 1, 3).reshape(b, n, t * c))
        # predict the change from the last speed, easier than predicting speed itself
        return x[:, -1, :, 0:1] + self.head(h)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + 256]) for i in range(0, len(x), 256)]).numpy()


def train(model, tr, va, epochs=60, patience=8, lr=3e-3, bs=64):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        idx = torch.randperm(len(tr[0]))
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            loss = (model(tr[0][b]) - tr[1][b]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(np.abs(predict(model, va[0]) - va[1].numpy()).mean())
        print(f"epoch {ep:2d}  val MAE (normalized) {val:.4f}")
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    return best


def mae_by_horizon(pred, true):
    return np.abs(pred - true).mean(axis=(0, 1))


def run():
    t0 = time.time()
    set_seed()
    OUT.mkdir(exist_ok=True)
    links = pd.read_csv(DATA / "links.csv").sort_values("link_id")
    link_ids = links["link_id"].tolist()
    A_hat = build_adjacency(links)
    X, _, slots = load_tensor(link_ids)
    print("tensor (time, nodes, features):", X.shape)

    n = len(X)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)
    mean, std = fit_norm(X[:n_tr])
    Xn = ((X - mean) / std).astype(np.float32)
    # split by time first, then cut windows inside each part, so no window crosses a border
    bounds = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, n)}
    data = {k: make_windows(Xn, slots, lo, hi) for k, (lo, hi) in bounds.items()}
    print({k: len(v[1]) for k, v in data.items()}, "windows (train/val/test)")

    model = STGCN(torch.tensor(A_hat, dtype=torch.float32))
    train(model, data["train"][1:3], data["val"][1:3])

    _, xt, yt, _ = data["test"]
    to_kmh = lambda z: z * std[0] + mean[0]
    true = to_kmh(yt.numpy())
    pred = to_kmh(predict(model, xt))
    last = np.repeat(to_kmh(xt[:, -1, :, 0].numpy())[:, :, None], T_OUT, axis=2)
    table = {"STGCN": mae_by_horizon(pred, true),
             "last value": mae_by_horizon(last, true)}

    print("\nTest MAE (km/h)")
    print("horizon   " + "  ".join(f"{k:>12}" for k in table))
    for h in range(T_OUT):
        print(f"{5 * (h + 1):3d} min   " + "  ".join(f"{v[h]:12.3f}" for v in table.values()))
    print("mean      " + "  ".join(f"{v.mean():12.3f}" for v in table.values()))

    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                "link_ids": link_ids}, OUT / "stgcn.pt")
    result = {k: [round(float(x), 3) for x in v] for k, v in table.items()}
    result["seconds"] = round(time.time() - t0, 1)
    (OUT / "dl_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"done in {result['seconds']} s")
    return result


if __name__ == "__main__":
    run()