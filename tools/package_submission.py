"""Build and audit code_<team_number>.zip for final project submission.
Usage: python tools/package_submission.py <team_number> [--model models/peter_robust_hier_svm.npz]
"""
import argparse, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_FILES = [
    "infer.py",
    "Dockerfile",
    ".dockerignore",
    "requirements.txt",
    "README.md",
    "configs/feature_subset.json",
    "results/leaderboard.csv",
]
INCLUDE_DIRS = ["src", "tools"]
EXCLUDE_PARTS = {"__pycache__", ".git", ".venv", "venv", "mock_data"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".so", ".dylib", ".dll", ".DS_Store"}


def collect_files(model_path: Path):
    files = []
    for rel in INCLUDE_FILES:
        p = ROOT / rel
        if p.is_file():
            files.append(p)
    for d in INCLUDE_DIRS:
        base = ROOT / d
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in EXCLUDE_PARTS for part in p.parts):
                    continue
                if p.suffix in EXCLUDE_SUFFIXES or p.name == ".DS_Store":
                    continue
                files.append(p)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Pre-trained model artifact missing at {model_path}. Run the training script first."
        )
    files.append(model_path)
    return sorted(set(files))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("team_number", help="Team number for code_<team_number>.zip")
    ap.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "peter_robust_hier_svm.npz",
        help="Path to pre-trained model artifact to bundle",
    )
    args = ap.parse_args()
    model_path = args.model if args.model.is_absolute() else (ROOT / args.model)
    files = collect_files(model_path)
    out_zip = ROOT / f"code_{args.team_number}.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT))
    print(f"Created {out_zip} ({out_zip.stat().st_size / 1024 / 1024:.2f} MB, {len(files)} files)")
    for p in files:
        print("  +", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
