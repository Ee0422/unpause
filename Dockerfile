FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8765 \
    UNPAUSE_WHISPER_MODEL=base.en \
    UNPAUSE_MODEL_CACHE_DIR=/app/.cache/kokoro \
    HF_HOME=/app/.cache/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
    espeak-ng \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY video_bridge/requirements-bridge.txt /app/video_bridge/requirements-bridge.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/video_bridge/requirements-bridge.txt

COPY audio /app/audio
COPY video /app/video
COPY ai /app/ai
COPY video_bridge /app/video_bridge

# Pre-warm quantized Kokoro weights during build if PREWARM_MODELS=1
ARG PREWARM_MODELS=1
RUN if [ "$PREWARM_MODELS" = "1" ]; then \
      python -c "import sys; sys.path.insert(0, '/app/video_bridge'); from tts_engine import get_tts_engine; ok = get_tts_engine().ensure_loaded(download_if_missing=True); print('KOKORO_PREWARM:', ok)"; \
    fi

EXPOSE 8765

CMD ["sh", "-c", "uvicorn video_bridge.server:app --host 0.0.0.0 --port ${PORT:-8765}"]
