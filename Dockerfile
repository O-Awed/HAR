FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Compile portable C99 inference accelerator inside the container (never ship host .so binaries)
RUN gcc -O3 -shared -fPIC src/c/hier_svm_infer.c -o src/c/hier_svm_infer.so -lm

ENV HAR_MODEL_MODULE=src.pipelines.peter_robust_hier_svm

ENTRYPOINT ["python", "/app/infer.py"]
CMD ["--data-dir", "/data", "--output-dir", "/out"]
