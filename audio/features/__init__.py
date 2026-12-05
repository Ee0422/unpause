"""Stage 1 real-time acoustic DSP, VAD, English STT, and disfluency detection."""

from audio.features.disfluency import count_hedges, detect_disfluencies, normalize_token
from audio.features.dsp import AcousticFeatureExtractor, compute_rms_dbfs, estimate_f0_yin, pcm_s16le_to_f32
from audio.features.stt import ChunkedEnglishSTT, DEFAULT_WHISPER_MODEL, VERBATIM_INITIAL_PROMPT
from audio.features.vad import PauseInterval, VadFrameResult, VoiceActivityDetector

__all__ = [
    "AcousticFeatureExtractor",
    "ChunkedEnglishSTT",
    "DEFAULT_WHISPER_MODEL",
    "PauseInterval",
    "VERBATIM_INITIAL_PROMPT",
    "VadFrameResult",
    "VoiceActivityDetector",
    "compute_rms_dbfs",
    "count_hedges",
    "detect_disfluencies",
    "estimate_f0_yin",
    "normalize_token",
    "pcm_s16le_to_f32",
]
