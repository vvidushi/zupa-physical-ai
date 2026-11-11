# ZUPA data pipeline, batch mode (zupa/pipeline/batch.py).
#   docker build -t zupa-pipeline .
#   docker run --rm -v zupa-data:/data zupa-pipeline --batch-size 20
# Everything it writes (processed episodes, warehouse, report, listings cache) lands in
# the zupa-data volume at /data; raw data is streamed and never stored.
FROM python:3.11-slim

# ffmpeg decodes AgileX's AV1 videos (OpenCV wheels cannot); gcc builds numcodecs
# where no wheel exists for the CPU (Apple-silicon Docker is linux/arm64)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir "numpy>=1.24,<2.3" "pyyaml>=6.0" "zarr==2.18.3" "numcodecs==0.13.1" \
    "opencv-python-headless>=4.9" "duckdb>=1.1" "scipy>=1.11"
COPY pyproject.toml ./
COPY zupa ./zupa
COPY configs ./configs
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps -e .

ENV ZUPA_DATA=/data PYTHONUNBUFFERED=1
VOLUME /data
ENTRYPOINT ["python", "-m", "zupa.pipeline.batch"]
