FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV HAR_MODEL_MODULE=src.pipelines.activity_svm_310_eps005

ENTRYPOINT ["python", "/app/infer.py"]
CMD ["--data-dir", "/data", "--output-dir", "/out"]
