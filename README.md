# HAR — Human Activity Recognition

## Project Structure

```text
HAR/
├── data/
│   ├── raw/                 # Immutable raw datasets (Device_A, Device_B) + checksums
│   └── processed/           # Cleaned / feature-engineered data (ignored by Git)
├── docs/                    # Project specification & documentation
├── models/                  # Trained model artifacts
├── notebooks/               # Exploratory analysis & experiment notebooks
├── results/                 # Figures, metrics, and evaluation outputs
├── scripts/                 # Helper & dataset-protection scripts
└── src/                     # Reusable Python source code
```

## Six-Class RBF SVM

This branch's candidate uses the 440-feature stable subset, `StandardScaler`,
and an RBF-kernel SVM (`C=1`, `gamma=scale`). Evaluate it using the frozen
two-device Leave-One-Device-Out harness:

```powershell
python -m src.lodo_eval src.pipelines.svm_rbf_6class
```

Fit the final model on both training devices, then run inference. The trained
artifact is generated locally under `models/` and is ignored by Git:

```powershell
python -m src.train_svm_rbf_6class
python infer.py data
```

`infer.py` writes `results.txt` and `time.txt` to the current working directory.
Inference timing covers per-sample prediction and its model preprocessing, excluding
CSV reading and model loading.

## Dataset Protection

The raw dataset under `data/raw/` is protected against accidental edits in three ways:

1. **Read-Only file attributes (Windows):** Files in `data/raw/` are marked Read-Only (`+R`), so scripts or editors cannot overwrite them.
2. **SHA-256 Checksums:** `data/raw/checksums.sha256` stores the original hashes so you can verify integrity anytime.
3. **Git pre-commit hook & version history:** A local pre-commit hook blocks commits that modify or delete existing files in `data/raw/`. If a file is ever changed, restore it with:
   ```powershell
   git checkout -- data/raw/
   ```

To re-apply the read-only lock, install the Git hook on a new clone, or verify checksums, run:
```powershell
.\scripts\protect_dataset.ps1
```
