"""Gradio demo for the Peter robust hierarchical HAR model."""
import csv
from pathlib import Path

import gradio as gr
import numpy as np
import spaces

from src.pipelines.peter_robust_hier_svm import MODEL_PATH, PeterRobustHierSVM


N_FEATURES = 561
N_CLASSES = 6
MODEL = PeterRobustHierSVM.load(MODEL_PATH, use_c=False)


def read_sample(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Upload a CSV file containing one sample")

    path = Path(uploaded_file)
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if not row or all(not value.strip() for value in row):
                continue
            row = [value.strip() for value in row]
            if row[:N_FEATURES] == [str(index) for index in range(N_FEATURES)]:
                continue
            try:
                values = [float(value) for value in row]
            except ValueError as exc:
                raise ValueError("CSV sample must contain numeric feature values") from exc
            if len(values) < N_FEATURES:
                raise ValueError(
                    f"CSV sample has {len(values)} values; expected at least {N_FEATURES}"
                )
            return np.asarray(values[:N_FEATURES], dtype=np.float64)

    raise ValueError("CSV file contains no sample")


@spaces.GPU
def predict_activity(uploaded_file):
    sample = read_sample(uploaded_file)
    prediction = MODEL.predict(sample.reshape(1, -1))
    if len(prediction) != 1:
        raise ValueError("model must return exactly one prediction per sample")
    label = int(prediction[0])
    if not 0 <= label < N_CLASSES:
        raise ValueError(f"model returned invalid activity label {label}; expected 0-5")
    return label


demo = gr.Interface(
    fn=predict_activity,
    inputs=gr.File(label="Upload one sample CSV", file_types=[".csv"], type="filepath"),
    outputs=gr.Number(label="Predicted activity class (0-5)", precision=0),
    title="Human Activity Recognition",
    description="Upload a CSV containing one 561-feature sample to get its predicted class.",
)


if __name__ == "__main__":
    demo.launch()
