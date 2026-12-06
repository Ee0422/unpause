FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8765 \
    UNPAUSE_WHISPER_MODEL=base.en \
    UNPAUSE_KOKORO_VARIANT=fp16 \
    UNPAUSE_SKIP_SERVER_MP=1 \
    UNPAUSE_MODEL_CACHE_DIR=/app/.cache/kokoro \
    HF_HOME=/app/.cache/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    espeak-ng \
    libgl1 \
    libglib2.0-0 \
    libportaudio2 \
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

# Ensure Git LFS model weights are real binaries (fetch from GitHub LFS media if Railway cloned pointers)
RUN python -c "import os, sys, urllib.request; rels=['video/deepfashion2.onnx', 'video/models/face_landmarker.task']; [ (os.makedirs(os.path.dirname('/app/' + r), exist_ok=True), print('Fetching LFS:', r), urllib.request.urlretrieve('https://media.githubusercontent.com/media/Ee0422/unpause/main/' + r, '/app/' + r)) for r in rels if not os.path.exists('/app/' + r) or os.path.getsize('/app/' + r) < 100000 ]; bad=[r for r in rels if not os.path.exists('/app/' + r) or os.path.getsize('/app/' + r) < 100000]; sys.exit('Missing/pointer Git LFS weights: ' + ', '.join(bad)) if bad else print('LFS_WEIGHTS_OK')"

# Pre-warm quantized Kokoro weights, default voice cues, and Whisper STT during build if PREWARM_MODELS=1
ARG PREWARM_MODELS=1
RUN if [ "$PREWARM_MODELS" = "1" ]; then \
      python -c "import os, sys; sys.path.insert(0, '/app/video_bridge'); from tts_engine import DEFAULT_VOICE_ID, STATIC_PREMADE_LINES, get_tts_engine; eng = get_tts_engine(); ok = eng.ensure_loaded(download_if_missing=True); [eng.synthesize_wav(line, voice_id=DEFAULT_VOICE_ID) for line in STATIC_PREMADE_LINES] if ok else None; print('KOKORO_PREWARM:', ok); from faster_whisper import WhisperModel; WhisperModel(os.environ.get('UNPAUSE_WHISPER_MODEL', 'base.en'), device='cpu', compute_type='int8'); print('WHISPER_PREWARM: True')"; \
    fi

EXPOSE 8765

CMD ["sh", "-c", "uvicorn video_bridge.server:app --host 0.0.0.0 --port ${PORT:-8765}"]
