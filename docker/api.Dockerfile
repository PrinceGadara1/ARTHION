# docker/api.Dockerfile
#
# Single multi-arch (amd64 + arm64) Python image shared by:
#   - api          (uvicorn src.api.main:app)
#   - publisher    (python main.py stream-prices)
#   - alert-worker (python main.py check-alerts)
#
# Installs CPU-only PyTorch wheels explicitly so CUDA wheels are never pulled.

FROM python:3.11.18-slim-bookworm

ARG APP_UID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HOME=/cache/huggingface \
    HF_CACHE_DIR=/cache/huggingface

# libgomp1: OpenMP runtime required by LightGBM / XGBoost on amd64 and arm64.
# curl: used by Docker Compose healthchecks.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first, then ML + API requirements using the CPU
# extra index so pip never resolves CUDA wheels on linux/amd64.
COPY requirements.txt requirements-api.txt requirements-ml.txt /tmp/reqs/
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/reqs/requirements-ml.txt \
        -r /tmp/reqs/requirements-api.txt && \
    rm -rf /tmp/reqs

# Run as non-root UID matching host/AIRFLOW_UID with primary group 0 so bind-mounted
# data/models/reports/logs and the persisted HF cache volume are shared cleanly.
RUN useradd --uid "${APP_UID}" --gid 0 --create-home --shell /bin/bash app && \
    mkdir -p /app/data /app/models /app/reports /app/logs /cache/huggingface && \
    chown -R "${APP_UID}:0" /app /cache/huggingface && \
    chmod -R g+rwX /app /cache/huggingface

WORKDIR /app

# Explicit COPYs keep .env, .venv, node_modules, data, and .git out of the image.
COPY --chown=${APP_UID}:0 config/ ./config/
COPY --chown=${APP_UID}:0 src/ ./src/
COPY --chown=${APP_UID}:0 migrations/ ./migrations/
COPY --chown=${APP_UID}:0 alembic.ini main.py ./

USER ${APP_UID}:0

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
