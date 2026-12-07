"""Shared data loading. Label column is 'target'; the other 561 columns are features."""
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SEED = 42

def load_device(name):
    df = pd.read_csv(RAW / f"Device_{name}" / "train_data.csv")
    y = df["target"].to_numpy(dtype=int)
    X = df.drop(columns="target").to_numpy(dtype=np.float64)
    return X, y

def load_all():
    return {d: load_device(d) for d in "AB"}
