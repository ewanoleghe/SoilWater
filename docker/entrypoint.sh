#!/usr/bin/env bash
set -e

# Dispatch based on the first argument:
#   streamlit → run the Streamlit app (default)
#   api       → run the FastAPI service
#   train     → run train_data.py
#   shell     → drop into bash
#   <other>   → exec as-is

CMD="${1:-streamlit}"
shift || true

case "$CMD" in
  streamlit)
    echo "[entrypoint] Starting Streamlit on :8501"
    exec streamlit run app/streamlit_app.py \
        --server.address 0.0.0.0 \
        --server.port 8501 \
        --server.headless true \
        "$@"
    ;;
  api)
    echo "[entrypoint] Starting FastAPI on :8000"
    exec uvicorn api.main:app \
        --host 0.0.0.0 \
        --port 8000 \
        "$@"
    ;;
  train)
    echo "[entrypoint] Running training"
    exec python train_data.py "$@"
    ;;
  shell)
    exec bash "$@"
    ;;
  *)
    exec "$CMD" "$@"
    ;;
esac