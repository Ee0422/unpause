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

# Verify Git LFS model weights are real binaries (not pointer stubs)
RUN python -c "import os, sys; paths=['/app/video/deepfashion2.onnx', '/app/video/models/face_landmarker.task']; bad=[p for p in paths if not os.path.exists(p) or os.path.getsize(p) < 100000]; sys.exit('Missing/pointer Git LFS weights: ' + ', '.join(bad)) if bad else print('LFS_WEIGHTS_OK')"

# Pre-warm quantized Kokoro weights, default voice cues, and Whisper STT during build if PREWARM_MODELS=1
ARG PREWARM_MODELS=1
RUN if [ "$PREWARM_MODELS" = "1" ]; then \
      python -c "import os, sys; sys.path.insert(0, '/app/video_bridge'); from tts_engine import DEFAULT_VOICE_ID, STATIC_PREMADE_LINES, get_tts_engine; eng = get_tts_engine(); ok = eng.ensure_loaded(download_if_missing=True); [eng.synthesize_wav(line, voice_id=DEFAULT_VOICE_ID) for line in STATIC_PREMADE_LINES] if ok else None; print('KOKORO_PREWARM:', ok); from faster_whisper import WhisperModel; WhisperModel(os.environ.get('UNPAUSE_WHISPER_MODEL', 'base.en'), device='cpu', compute_type='int8'); print('WHISPER_PREWARM: True')"; \
    fi

EXPOSE 8765

CMD ["sh", "-c", "uvicorn video_bridge.server:app --host 0.0.0.0 --port ${PORT:-8765}"]
