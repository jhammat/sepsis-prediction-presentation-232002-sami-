# =========================================================================
# Multi-Stage Dockerfile for Mandatory PHP 8.3 REST API Backend
# Stage 1 (validator): syntax-check all PHP code and run PHP unit tests
# Stage 2 (runtime): clean PHP 8.3 CLI server exposing port 8000 with CORS
# =========================================================================

# Stage 1: Validate PHP syntax & unit tests during image build
FROM php:8.3-cli-bookworm AS validator
WORKDIR /app
COPY backend/ ./backend/
COPY data/ ./data/
RUN php -l backend/public/index.php \
    && php -l backend/src/ClinicalHelper.php \
    && php -l backend/router.php \
    && php backend/tests/api_test.php

# Stage 2: Clean runtime container
FROM php:8.3-cli-bookworm AS runtime
WORKDIR /app

# Install curl & python3 for healthchecks and native Ansible container management
RUN apt-get update && apt-get install -y --no-install-recommends curl python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=validator /app/backend ./backend
COPY --from=validator /app/data ./data

ENV DATA_DIR=/app/data
ENV ML_SERVICE_URL=http://ml-service:5000
ENV CORS_ORIGIN=*

EXPOSE 8000
CMD ["php", "-S", "0.0.0.0:8000", "/app/backend/router.php"]
