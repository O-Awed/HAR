"""Create data/mock/1.csv..N.csv from the training data (single row each, with header, no label).
Also writes data/mock_labels.txt. Usage: python tools/make_mock_data.py [N=100]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RAW

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
df = pd.read_csv(RAW / "Device_B" / "train_data.csv").sample(n, random_state=0)
out = Path("data") / "mock"; out.mkdir(parents=True, exist_ok=True)
for old_sample in out.glob("[0-9]*.csv"):
    old_sample.unlink()
feats = df.drop(columns="target")
for i, (_, row) in enumerate(feats.iterrows(), 1):
    pd.DataFrame([row.values], columns=feats.columns).to_csv(out / f"{i}.csv", index=False)
Path("data/mock_labels.txt").write_text("\n".join(map(str, df["target"].tolist())) + "\n")
print("wrote", n, "files to", out)
