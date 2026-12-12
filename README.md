# HAR - Human Activity Recognition

This repository implements a robust hierarchical SVM for Human Activity Recognition
using the provided two-device dataset.

## Hugging Face Demo

[Human Activity Recognition app](https://huggingface.co/spaces/Abdallahs-Code/HAR)

## Model Results

- **Model:** Robust Hierarchical SVM with a C99 inference accelerator
- **LODO accuracy:** 98.75% (A→B: 98.72%, B→A: 98.78%)
- **Sit/Stand macro-F1:** 0.9693
- **Latency:** 0.146 ms/sample with C99; 0.386 ms/sample with NumPy
- **Parity:** 100% across all 7,209 samples

## Repository Structure

```text
HAR/
├── data/
│   ├── raw/                 # Labeled training datasets
│   ├── processed/           # Generated data
│   └── mock/                # Local test samples
├── docs/                    # Project specification
├── deployment/              # Hugging Face deployment
├── models/                  # Trained model artifacts
├── results/leaderboard.csv
├── scripts/                 # Dataset protection utilities
├── src/
│   ├── data.py
│   ├── train_peter_robust_hier_svm.py
│   ├── lodo_eval.py
│   └── pipelines/peter_robust_hier_svm.py
└── tools/                   # Submission and validation utilities
```

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Train and Evaluate

```powershell
python -m src.train_peter_robust_hier_svm
python -m src.lodo_eval src.pipelines.peter_robust_hier_svm
```

## Run Inference

```powershell
python infer.py --data-dir /path/to/data --output-dir /path/to/out
```

Numbered 561-feature CSV files are read from the input directory. The output
directory receives `results.txt` and `time.txt`.

## Docker

```powershell
docker build -t har-infer .
docker run --rm --network none `
  -v "${PWD}/data/mock:/data" `
  -v "${PWD}/out:/out" `
  har-infer
```

The container compiles the C99 accelerator during the build.

## Validation and Packaging

```powershell
# Compile and verify NumPy/C99 prediction parity
gcc -O3 -shared -fPIC src/c/hier_svm_infer.c -o src/c/hier_svm_infer.so -lm
python tools/verify_c_parity.py

# Validate output files against the submission format
python infer.py --data-dir data/mock --output-dir .
python tools/check_submission.py 100 data/mock_labels.txt

# Create code_6.zip
python tools/package_submission.py 6
```

`tools/make_mock_data.py` creates 100 numbered test samples in `data/mock/`.

## Dataset Protection

The raw dataset is marked read-only, has SHA-256 checksums, and is protected by
the local Git pre-commit hook:

```powershell
.\scripts\protect_dataset.ps1
```
