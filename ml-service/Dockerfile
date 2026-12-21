# =========================================================================
# Multi-Stage Dockerfile for Python 3.11 Conformal ML Inference Engine
# Stage 1 (builder): build an isolated virtualenv with pinned ML dependencies
# Stage 2 (runtime): slim runtime image with libgomp1, model bundle & data
# =========================================================================

FROM python:3.11-slim-bookworm AS builder
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY ml-service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app

# libgomp1 is required by LightGBM & XGBoost; curl enables Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV DATA_DIR=/app/data
ENV PORT=5000

COPY ml-service/app.py ml-service/utils.py ml-service/sepsis_prediction_model.pkl ./
COPY ml-service/tests ./tests
COPY data ./data

EXPOSE 5000
CMD ["python", "app.py"]
