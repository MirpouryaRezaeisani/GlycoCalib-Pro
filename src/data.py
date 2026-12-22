import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def find_main_csv(data_dir: str) -> str:
    csvs = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {data_dir}")
    for c in sorted(csvs, key=os.path.getsize, reverse=True):
        if "main" in os.path.basename(c).lower():
            return c
    return max(csvs, key=os.path.getsize)


def detect_columns(cols):
    low = {c.lower().strip(): c for c in cols}

    def pick(cands):
        for cand in cands:
            if cand in low:
                return low[cand]
        for cand in cands:
            for k, orig in low.items():
                if cand in k:
                    return orig
        return None

    pid_col = pick(["patient_id", "ptid", "subject_id", "patient", "subject", "id"])
    val_col = pick(["glucose_mgdl", "glucosecgm", "glucose", "cgm", "measurement", "bgc", "value"])
    ts_col = pick(["timestamp", "ts", "datetime", "date_time", "time"])
    return pid_col, val_col, ts_col


def load_diadata_patients(data_dir: str, max_patients: int = 160, min_readings: int = 1500):
    csv_path = find_main_csv(data_dir)
    print(f"Streaming real T1D dataset: {csv_path}")

    header = pd.read_csv(csv_path, nrows=5)
    pid_col, val_col, ts_col = detect_columns(header.columns)
    assert pid_col and val_col and ts_col, f"Columns not detected in {list(header.columns)}"
    print(f"Detected columns -> Patient: '{pid_col}' | Glucose: '{val_col}' | Time: '{ts_col}'")

    patient_chunks = {}
    selected_pids = []
    seen = set()
    pool_limit = int(max_patients * 1.5)

    for chunk in tqdm(pd.read_csv(csv_path, usecols=[pid_col, val_col, ts_col], chunksize=1_000_000, low_memory=False), desc="Reading CSV chunks"):
        for pid, grp in chunk.groupby(pid_col, sort=False):
            if pid not in seen:
                if len(selected_pids) >= pool_limit:
                    continue
                seen.add(pid)
                selected_pids.append(pid)
                patient_chunks[pid] = []
            patient_chunks[pid].append(grp)

    patients = {}
    for pid in tqdm(selected_pids, desc="Cleaning patient series"):
        if len(patients) >= max_patients:
            break
        df = pd.concat(patient_chunks[pid], ignore_index=True)
        ts = pd.to_datetime(df[ts_col], errors="coerce")
        bg = pd.to_numeric(df[val_col], errors="coerce")
        clean = pd.DataFrame({"ts": ts, "bg": bg}).dropna()
        clean = clean[(clean["bg"] >= 35.0) & (clean["bg"] <= 450.0)]
        clean = clean.sort_values("ts").drop_duplicates("ts")
        if len(clean) >= min_readings:
            patients[str(pid)] = clean.reset_index(drop=True)

    total_pts = sum(len(df) for df in patients.values())
    print(f"Ready: {len(patients)} real T1D patients | {total_pts:,} valid CGM readings")
    return patients


def extract_segments(df: pd.DataFrame, dt_min: int = 5, max_gap_min: int = 20):
    ts_min = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds().values / 60.0
    bg = df["bg"].values.astype(np.float32)

    diffs = np.diff(ts_min)
    split_idx = np.where(diffs > max_gap_min + 0.5)[0] + 1
    bounds = np.concatenate(([0], split_idx, [len(bg)]))

    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 65:
            continue
        t_s, y_s = ts_min[a:b], bg[a:b]
        t_grid = np.arange(t_s[0], t_s[-1] + 1e-6, dt_min)
        if len(t_grid) < 65:
            continue
        segs.append(np.interp(t_grid, t_s, y_s).astype(np.float32))
    return segs


def build_trajectory_windows(segs, lookback: int, horizon: int, max_windows: int):
    X_list, y_list = [], []
    total_len = lookback + horizon
    for seg in segs:
        n_win = len(seg) - total_len + 1
        if n_win <= 0:
            continue
        idx_x = np.arange(lookback)[None, :] + np.arange(n_win)[:, None]
        idx_y = np.arange(lookback, total_len)[None, :] + np.arange(n_win)[:, None]
        X_list.append(seg[idx_x])
        y_list.append(seg[idx_y])

    if not X_list:
        return np.empty((0, lookback), dtype=np.float32), np.empty((0, horizon), dtype=np.float32)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    if len(X) > max_windows:
        X = X[-max_windows:]
        y = y[-max_windows:]
    return X, y


def build_temporal_splits(patients: dict, cfg: dict):
    X_tr, y_tr = [], []
    X_va, y_va = [], []
    per_patient = {}

    for pid, df in tqdm(patients.items(), desc="Building temporal windows"):
        segs = extract_segments(df, dt_min=cfg["dt_min"], max_gap_min=20)
        X, y = build_trajectory_windows(segs, cfg["lookback_steps"], cfg["horizon_steps"], cfg["max_windows_per_patient"])
        n = len(X)
        if n < 500:
            continue

        i_tr = int(n * 0.60)
        i_va = int(n * 0.80)

        X_tr.append(X[:i_tr])
        y_tr.append(y[:i_tr])
        X_va.append(X[i_tr:i_va])
        y_va.append(y[i_tr:i_va])

        per_patient[pid] = {
            "X_cal": X[i_tr:i_va],
            "y_cal": y[i_tr:i_va],
            "X_test": X[i_va:],
            "y_test": y[i_va:],
        }

    data = {
        "X_train": np.concatenate(X_tr, axis=0),
        "y_train": np.concatenate(y_tr, axis=0),
        "X_val": np.concatenate(X_va, axis=0),
        "y_val": np.concatenate(y_va, axis=0),
        "per_patient": per_patient,
    }
    print(f"Windows -> Train: {len(data['X_train']):,} | Val/Cal: {len(data['X_val']):,} | Test Patients: {len(per_patient)}")
    return data


class TrajectoryDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, scale: float = 400.0):
        self.X = X
        self.y = y
        self.scale = np.float32(scale)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx] / self.scale).unsqueeze(-1)
        y = torch.from_numpy(self.y[idx] / self.scale)
        return x, y
