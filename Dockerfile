# ZUPA Serverless Parquet Warehouse & Azure Blob Pipeline
#
# Build:
#   docker build -t zupa-warehouse .
#
# Run Azure Blob warehouse commands (pass .env via --env-file):
#   docker run --rm --env-file scripts/warehouse_design/azure_warehouse/.env zupa-warehouse bootstrap
#   docker run --rm --env-file scripts/warehouse_design/azure_warehouse/.env \
#     -v "$PWD/scripts/warehouse_design/local_sample/warehouse_root:/warehouse_root:ro" \
#     zupa-warehouse publish --local-root /warehouse_root --release dev-v1
#   docker run --rm --env-file scripts/warehouse_design/azure_warehouse/.env zupa-warehouse verify --release dev-v1
FROM python:3.11-slim

# ffmpeg decodes video streams where OpenCV wheels cannot; gcc supports native wheels
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Core + Serverless Parquet + Azure Blob dependencies (no DuckDB / no Zarr)
COPY scripts/warehouse_design/azure_warehouse/requirements.txt /tmp/azure_reqs.txt
RUN pip install --no-cache-dir \
    "numpy>=1.24,<2.3" \
    "pandas>=2.2" \
    "pyarrow>=17.0" \
    "pyyaml>=6.0" \
    "opencv-python-headless>=4.9" \
    "scipy>=1.11" \
    -r /tmp/azure_reqs.txt

COPY pyproject.toml ./
COPY configs ./configs
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps -e .

ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "scripts/warehouse_design/azure_warehouse/azure_blob_warehouse.py"]
CMD ["--help"]
