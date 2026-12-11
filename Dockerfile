FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV HAR_MODEL_MODULE=src.pipelines.svm_rbf_6class_310

ENTRYPOINT ["python", "/app/infer.py"]
CMD ["--data-dir", "/data", "--output-dir", "/out"]
