# ─────────────────────────────────────────────────────────────
# SoilHydraPredict — single image for both Streamlit and FastAPI
# ─────────────────────────────────────────────────────────────
FROM python:3.11-slim

# System deps: build tools for scipy/lightgbm wheels, curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Python deps first (better layer caching)
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# API extras (optional — comment out if you don't want the API in the image)
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

# App code
COPY src/ ./src/
COPY app/ ./app/
COPY api/ ./api/
COPY config/ ./config/
COPY assets/ ./assets/
COPY train_data.py ./

# Entrypoint
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# Models + data dirs are mounted at runtime; create empty placeholders
RUN mkdir -p /app/models /app/data && chown -R appuser:appuser /app

USER appuser

# Streamlit port (API port 8000 is exposed by docker-compose, not baked in)
EXPOSE 8501

# Default env: point Streamlit at the right paths
ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PYTHONPATH=/app/src:/app

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["streamlit"]