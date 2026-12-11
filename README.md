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

## Model Experimentation

The main branch is a model-neutral harness; it does not include a trained classifier.
To try a model, add a pipeline module under `src/pipelines/` that exposes
`build()`, returning an estimator with `fit(X, y)` and `predict(X)`. Evaluate it
with the frozen two-device Leave-One-Device-Out harness:

```powershell
python -m src.lodo_eval src.pipelines.your_model
```

Optionally record the metrics in `results/leaderboard.csv`:

```powershell
python -m src.lodo_eval src.pipelines.your_model --log results/leaderboard.csv --owner NAME --desc "MODEL DESCRIPTION"
```

`infer.py` preserves the input ordering, timing, and output-file scaffold.
Implement its `load_model()` and `predict()` hooks for the model you are testing;
they intentionally raise `NotImplementedError` until implemented.

## Current Model: `hgb_310`

- **Features:** the 310 clean features, indices 0-14 and 266-560 (selected inside the pipeline, so inputs stay 561 columns).
- **Model:** `HistGradientBoostingClassifier(random_state=42)` — best of 9 candidates compared in
  `src/compare_models_310.py` (results in `results/model_comparison_310.csv`).
- **Cross-device results:** train A -> test B 98.00% acc / 0.980 macro-F1; train B -> test A 98.34% / 0.984
  (details and confusion matrices in `results/cross_device_hgb_310.txt` and `results/confusion_hgb_310.png`).
- **Saved model:** `models/hgb_310.pkl`, trained on Device_A + Device_B with Python 3.13 and scikit-learn 1.10.0
  (pinned in `requirements.txt`; a pickle needs the same scikit-learn version to load). About 4 ms per sample.
  Note that `.gitignore` excludes `models/*.pkl`, so include it in the submission zip by hand.

Reproduce:

```powershell
python -m src.compare_models_310      # compare candidate models
python -m src.train_final_310         # cross-device metrics + retrain on A+B and save the model
python infer.py path\to\data          # writes results.txt and time.txt
```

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
