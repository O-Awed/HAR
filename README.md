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

## Run the trained model

From the repository root, install the dependencies and pass the folder containing
your numbered sample files (`1.csv`, `2.csv`, …). Each sample has 561 input
features in the original order. The model selects the 310 clean features itself.

```powershell
python -m pip install -r requirements.txt
python infer.py path/to/evaluation/data
```

By default, the script loads `models/activity_svm_310.npz`, trained on all 7,209 records
from A and B. It writes one predicted label per line to `results.txt` and one
prediction time in seconds per line to `time.txt`, both in the working directory.

## How the classifier works

The model is a **hierarchical support vector machine (SVM)**. An SVM uses
selected training examples, called support vectors, to learn the boundary
between classes. Here, specialized SVMs answer smaller classification questions
using the 310 zero-based features 0–14 and 266–560, inclusive.

1. **Activity group.** Nine motion and orientation features route each sample
   to locomotion, sitting/standing, or lying. Lying is already a final label.
2. **Locomotion.** For a moving sample, a second stage distinguishes walking,
   walking upstairs and walking downstairs. Both this stage and the first use
   Gaussian radial basis function (RBF) kernels, which assign greater
   similarity to samples that are closer in feature space.
3. **Sitting or standing.** For this pair, a binary SVM compares overall
   sensor readings and gives extra weight to device orientation. It compares
   the last three orientation features at two scales so that both small and
   broader differences in tilt influence the decision.

Each stage learns its scaling from its own training examples. The posture
stage also learns which features best separate sitting and standing.

## Cross-device evaluation

| Model | A → B | B → A | Mean accuracy |
| --- | ---: | ---: | ---: |
| RBF SVM, 440 features (main leaderboard) | 97.31% | 97.53% | 97.42% |
| Histogram gradient boosting, 310 features | 98.00% | 98.34% | 98.17% |
| Hierarchical SVM, 310 features | 98.95% | 99.00% | 98.97% |

The mean gives both directions equal weight and uses unrounded accuracies.
Internal four-fold experiments on Device A informed the kernel settings.
The A → B result therefore tests those settings on the device held out during
development. The B → A result uses a fresh fit on B and evaluates on the
device used for development. Hidden-test accuracy is unknown.

Reproduce both cross-device evaluations from the repository root.

```powershell
python -m src.lodo_eval src.pipelines.activity_svm_310
python -m src.lodo_eval src.pipelines.hgb_310
```

To regenerate the saved model on both devices, run the training module.

```powershell
python -m src.train_activity_svm
```

## Histogram gradient boosting

To use the saved HGB model on the same numbered CSVs, pass `--model hgb`.

```powershell
python infer.py path/to/evaluation/data --model hgb
```

The repository includes `models/hgb_310.pkl`, trained on both devices with
Python 3.13 and scikit-learn 1.10.0. Use the pinned dependencies in
`requirements.txt` to load it. This model had the highest mean accuracy of the
nine candidates in `results/model_comparison_310.csv`. The per-device metrics
and confusion matrices are in `results/cross_device_hgb_310.txt` and
`results/confusion_hgb_310.png`.

```powershell
python -m src.compare_models_310
python -m src.train_final_310
```

## Model experimentation

### Measure training and prediction time

From the repository root, run the benchmark to print a comparison for every
pipeline in `results/leaderboard.csv`. Add `--write` to refresh the timing
columns after all models finish.

```powershell
python -m src.benchmark_leaderboard
python -m src.benchmark_leaderboard --write
```

- **`fit_s_ab`** is wall-clock seconds for one fit on all 7,209 labeled records
  from A and B, including any preprocessing learned during fitting.
- **`predict_ms_per_sample`** is mean milliseconds to predict one record,
  including feature selection, scaling and classification. Each fitted pipeline
  processes the same 512 shuffled records (256 per device, seed 42), one record
  per call. The benchmark uses 16 warm-up calls followed by three timed passes.
  CSV reading, model loading and output writing are outside the timer.

The recorded benchmark used an Intel Core i7-1165G7 and one BLAS/OpenMP
thread. Compare timings from the same machine and run. The accuracy columns
come from separate cross-device evaluations.

For per-record times on your own numbered CSVs, run `python infer.py DATA_DIR`
for SVM or `python infer.py DATA_DIR --model hgb` for HGB. Each run writes
`time.txt` in seconds rounded to three decimals. Copy that file before
running the next model if you want to keep both sets of times.

### Add a model

To try another model, add a pipeline module under `src/pipelines/` that exposes
`build()`, returning an estimator with `fit(X, y)` and `predict(X)`. Evaluate it
with the frozen two-device Leave-One-Device-Out harness:

```powershell
python -m src.lodo_eval src.pipelines.your_model
```

Optionally record the metrics in `results/leaderboard.csv`:

```powershell
python -m src.lodo_eval src.pipelines.your_model --log results/leaderboard.csv --owner NAME --desc "MODEL DESCRIPTION"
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
