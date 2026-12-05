"""Stage 3 anti-nag coaching policy, half-duplex echo gate, and offline TTS."""

from audio.feedback.echo_gate import HalfDuplexEchoGate
from audio.feedback.policy import CoachingPolicy
from audio.feedback.tts import MockTTSBackend, PiperTTSBackend, TTSBackend, WindowsSapiTTSBackend

__all__ = [
    "CoachingPolicy",
    "HalfDuplexEchoGate",
    "MockTTSBackend",
    "PiperTTSBackend",
    "TTSBackend",
    "WindowsSapiTTSBackend",
]
