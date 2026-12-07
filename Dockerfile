FROM python:3.11-slim
WORKDIR /app
# Inference needs only numpy; the rest is for training/eval scripts.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Usage: docker run --network none -v /path/to/data:/data -v $(pwd)/out:/out IMAGE
ENTRYPOINT ["sh", "-c", "cd /out && python /app/infer.py /data"]
