# HAR — Human Activity Recognition

This repository is a model-neutral starting point for developing and evaluating
human-activity recognition models. It contains the shared dataset, a cross-device
evaluation harness, submission utilities, and a leaderboard of model results.
No classifier, trained model, or model-specific feature selection is included.

## Repository structure

```text
HAR/
├── data/
│   ├── raw/                 # Immutable labeled Device_A and Device_B datasets
│   └── processed/           # Optional generated data (ignored by Git)
├── docs/                    # Project specification
├── models/                  # Place model artifacts here for inference builds
├── notebooks/               # Experiments
├── results/
│   └── leaderboard.csv      # Recorded cross-device model results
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
`src.features.select_features` applies it. The inference runner passes all 561
features to the model, so model-specific feature selection and preprocessing
belong inside its prediction pipeline. Any learned preprocessing must be fit
within the estimator's `fit` workflow.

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
Each direction fits a fresh model. Model-specific feature selection and any
learned preprocessing must be fit only on training data.

## Six-class RBF SVM

This branch uses the six-class RBF SVM (`C=1`, `gamma=scale`) from
`svm-rbf-6-class`, with the shared 310-feature subset instead of its 440-feature
subset. The selector is part of the estimator pipeline, which accepts raw
561-feature samples in both evaluation and competition inference.

```powershell
python -m src.lodo_eval src.pipelines.svm_rbf_6class_310 --log results/leaderboard.csv --owner Abdallah --desc "RBF SVM on the shared 310 features"
```

Train the inference artifact on both devices before building the Docker image:

```powershell
python -m src.train_svm_rbf_6class_310
docker build -t har-infer .
```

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
