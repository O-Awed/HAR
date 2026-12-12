# HAR — Human Activity Recognition

This repository is a model-neutral starting point for developing and evaluating
human-activity recognition models. It contains the shared dataset, a cross-device
evaluation harness, submission utilities, and a leaderboard of model results.
No classifier, trained model, or model-specific feature selection is included.

## Hugging Face demo

Try the deployed [Human Activity Recognition app](https://huggingface.co/spaces/Abdallahs-Code/HAR).

## Repository structure

```text
HAR/
├── data/
│   ├── raw/                 # Immutable labeled Device_A and Device_B datasets
│   └── processed/           # Optional generated data (ignored by Git)
├── docs/                    # Project specification
├── deployment/              # Hugging Face Gradio Space files
├── models/                  # Place model artifacts here for inference builds
├── notebooks/               # Experiments
├── results/
│   └── leaderboard.csv      # Cross-device scores and mean inference time (seconds/sample)
├── scripts/                 # Dataset-protection utilities
├── src/
│   ├── data.py              # Shared dataset loading
│   ├── lodo_eval.py         # Leave-One-Device-Out evaluation harness
│   └── pipelines/           # Add your model pipeline here
└── tools/                   # Submission validation and mock-data utilities
```

## Set up

From the repository root, install the shared evaluation dependencies:

```powershell
python -m pip install -r requirements.txt
```

The shared loader in `src.data` returns the original 561 features and labels.
The common 310-feature subset is defined in `configs/feature_subset.json`;
`src.features.select_features` applies it. Both the evaluation harness and
inference runner pass all 561 features to the model, so model-specific feature
selection and preprocessing belong inside its pipeline. Any learned
preprocessing must be fit within the estimator's `fit` workflow.

## Add and evaluate a model

Add a module under `src/pipelines/` that exposes `build()`, returning a fresh
estimator with `fit(X, y)` and `predict(X)` methods. The evaluation harness
trains on one device and tests on the other in both directions:

```powershell
python -m src.lodo_eval src.pipelines.your_model
```

To append the results to the leaderboard:

```powershell
python -m src.lodo_eval src.pipelines.your_model --log results/leaderboard.csv --owner NAME --desc "MODEL DESCRIPTION"
```

The harness reports accuracy, sitting/standing macro-F1, and confusion matrices.
Each direction fits a fresh model. Put model-specific feature selection and
learned preprocessing in the estimator pipeline so training and inference use
the same transformations.

## Competition inference with Docker

The Docker image is for competition inference, not model evaluation. Build it
from your model branch so the branch's inference module and model artifact are
included:

```powershell
docker build -t har-infer .
docker run --rm --network none `
  -e HAR_MODEL_MODULE=src.pipelines.your_model `
  -v path/to/input:/data `
  -v path/to/output:/out `
  har-infer
```

The default model module is `src.pipelines.model`. A model branch should
provide that module (or set `HAR_MODEL_MODULE`) with a `load_model()` function
that returns an object implementing `predict(X)` for raw 561-feature inputs.
Numbered 561-feature input CSVs are read from `/data` and passed to the model;
the model handles any feature selection before prediction. The runner writes
`results.txt` and per-sample inference durations in `time.txt` to `/out`.

## Submission utilities

`tools/make_mock_data.py` creates numbered single-record CSVs from the labeled
data for local testing. `tools/check_submission.py` validates `results.txt` and
`time.txt` against the project submission format. These utilities do not select
or load a model.

## Dataset protection

The raw dataset under `data/raw/` is protected against accidental edits:

1. On Windows, files are marked read-only.
2. `data/raw/checksums.sha256` records their SHA-256 hashes.
3. A local Git pre-commit hook blocks changes to existing raw dataset files.

Run the following to verify checksums, re-apply read-only attributes, or install
the hook on a new clone:

```powershell
.\scripts\protect_dataset.ps1
```

## Branch: `peter/robust-hier-svm` (Submission-Ready Robust Hierarchical SVM + C99)

- **LODO Accuracy:** `98.75%` (A→B `98.72%`, B→A `98.78%`, Sit/Stand F1 `0.9693`)
- **Single-sample latency:** `0.146 ms/sample` with C99 `ctypes` (`0.386 ms/sample` pure-NumPy fallback), 100% prediction parity across all 7,209 samples.

### Train, compile (optional), verify, and package

```bash
# 1. Train and save models/peter_robust_hier_svm.npz (trained on Device_A + Device_B)
python -m src.train_peter_robust_hier_svm

# 2. (Optional locally; done automatically inside Dockerfile) Compile portable C99 accelerator
gcc -O3 -shared -fPIC src/c/hier_svm_infer.c -o src/c/hier_svm_infer.so -lm
python tools/verify_c_parity.py

# 3. Run inference (PDF positional CLI or Docker flags)
python infer.py /path/to/data
python infer.py --data-dir /path/to/data --output-dir /path/to/out

# 4. Build and run offline Docker container
docker build -t har-infer .
docker run --rm --network none -v "$PWD/mock_data:/data" -v "$PWD/out:/out" har-infer

# 5. Package code_<team_number>.zip (excludes raw data and host .so binaries)
python tools/package_submission.py <team_number>
```
