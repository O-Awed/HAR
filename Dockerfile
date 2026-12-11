FROM python:3.13-slim
WORKDIR /app
# Python 3.13 + pinned scikit-learn 1.10.0 match the environment that produced models/hgb_310.pkl.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Usage: docker run --network none -v /path/to/data:/data -v $(pwd)/out:/out IMAGE
ENTRYPOINT ["sh", "-c", "cd /out && python /app/infer.py /data"]
