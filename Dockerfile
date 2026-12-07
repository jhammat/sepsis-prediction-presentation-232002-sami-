FROM python:3.11-slim

WORKDIR /app

# OpenMP runtime required by LightGBM & XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, trained 2026 conformalized model bundle, result CSVs, and static UI
COPY app.py utils.py index.html sepsis_prediction_model.pkl ./
COPY *.csv ./
COPY static/ ./static/
COPY tests/ ./tests/

EXPOSE 5000

CMD ["python", "app.py"]
