# docker/airflow/Dockerfile
#
# Extends the pinned Apache Airflow 3.2.2 image with ARTHION Python dependencies
# so DAG tasks can import src/ and config/ directly inside LocalExecutor.
# Installs CPU-only PyTorch wheels explicitly so no CUDA wheels are pulled.

FROM apache/airflow:3.2.2

USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

USER airflow

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        scikit-learn \
        scipy \
        xgboost \
        lightgbm \
        optuna \
        shap \
        vaderSentiment \
        matplotlib \
        chromadb==1.5.9 \
        sentence-transformers==6.3.0 \
        google-genai==3.9.0 \
        pydantic==2.14.4
