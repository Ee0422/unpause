"""Speech-to-text transcription and hesitation/rate signal extraction."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SINGLE_FILLERS = {
    "um",
    "uh",
    "umm",
    "uhh",
    "er",
    "erm",
    "ah",
    "like",
    "basically",
    "actually",
    "literally",
}

MULTI_FILLERS = {
    ("you", "know"),
    ("i", "mean"),
    ("sort", "of"),
    ("kind", "of"),
}


def normalize_word(word: str) -> str:
    """Lowercase a token and strip leading/trailing punctuation."""
    cleaned = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", word.strip().lower())
    return cleaned


def detect_fillers(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect single-word and two-word filler phrases without double-counting."""
    events: list[dict[str, Any]] = []
    consumed_indices: set[int] = set()

    normalized = [normalize_word(str(w.get("word", ""))) for w in words]

    for idx in range(len(words) - 1):
        if idx in consumed_indices or (idx + 1) in consumed_indices:
            continue
        pair = (normalized[idx], normalized[idx + 1])
        if pair in MULTI_FILLERS:
            consumed_indices.add(idx)
            consumed_indices.add(idx + 1)
            events.append(
                {
                    "t_ms": int(words[idx].get("start_ms", 0)),
                    "type": "filler_word",
                    "value": f"{pair[0]} {pair[1]}",
                    "source": "stt",
                }
            )

    for idx, token in enumerate(normalized):
        if idx in consumed_indices:
            continue
        if token in SINGLE_FILLERS:
            events.append(
                {
                    "t_ms": int(words[idx].get("start_ms", 0)),
                    "type": "filler_word",
                    "value": token,
                    "source": "stt",
                }
            )

    events.sort(key=lambda item: item["t_ms"])
    return events


def _compute_wps(words: list[dict[str, Any]]) -> float:
    """Compute words per second across a list of timestamped words."""
    if not words:
        return 0.0
    start_ms = min(int(w.get("start_ms", 0)) for w in words)
    end_ms = max(int(w.get("end_ms", w.get("start_ms", 0))) for w in words)
    duration_sec = max((end_ms - start_ms) / 1000.0, 0.5)
    return len(words) / duration_sec


def detect_speed_spikes(
    words: list[dict[str, Any]],
    window_ms: int = 5000,
    baseline_ms: int = 20000,
    spike_ratio: float = 1.35,
    min_words_in_window: int = 6,
) -> tuple[float, list[dict[str, Any]]]:
    """Compare rolling speaking rate against the speaker's baseline pace."""
    if len(words) < min_words_in_window:
        return round(_compute_wps(words), 3), []

    sorted_words = sorted(words, key=lambda w: int(w.get("start_ms", 0)))
    warmup_words = [w for w in sorted_words if int(w.get("start_ms", 0)) <= baseline_ms]
    baseline_sample = warmup_words if len(warmup_words) >= min_words_in_window else sorted_words
    baseline_wps = _compute_wps(baseline_sample)

    if baseline_wps <= 0:
        return 0.0, []

    events: list[dict[str, Any]] = []
    last_emitted_t_ms: int | None = None
    step_ms = max(1000, window_ms // 5)

    first_t_ms = max(baseline_ms, int(sorted_words[0].get("start_ms", 0)))
    last_t_ms = int(sorted_words[-1].get("end_ms", sorted_words[-1].get("start_ms", 0)))

    # If the whole clip is shorter than baseline_ms, evaluate sliding windows from 0
    if not warmup_words or last_t_ms <= baseline_ms:
        first_t_ms = int(sorted_words[0].get("start_ms", 0))

    t = first_t_ms
    while t <= last_t_ms:
        win_end = t + window_ms
        in_window = [
            w
            for w in sorted_words
            if int(w.get("start_ms", 0)) >= t and int(w.get("start_ms", 0)) < win_end
        ]
        if len(in_window) >= min_words_in_window:
            window_wps = len(in_window) / (window_ms / 1000.0)
            ratio = window_wps / baseline_wps
            if ratio >= spike_ratio:
                trigger_t_ms = int(in_window[0].get("start_ms", t))
                if last_emitted_t_ms is None or (trigger_t_ms - last_emitted_t_ms) >= window_ms:
                    events.append(
                        {
                            "t_ms": trigger_t_ms,
                            "type": "speed_up",
                            "value": round(ratio, 2),
                            "source": "stt",
                        }
                    )
                    last_emitted_t_ms = trigger_t_ms
        t += step_ms

    return round(baseline_wps, 3), events


def build_transcript_payload(
    segments: list[dict[str, Any]],
    source: str,
    language: str = "en",
    duration_ms: int | None = None,
) -> dict[str, Any]:
    """Build standardized transcript.json payload with word timestamps and STT events."""
    normalized_segments: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []

    for idx, seg in enumerate(segments):
        seg_words: list[dict[str, Any]] = []
        for w in seg.get("words", []):
            word_entry = {
                "word": str(w.get("word", "")).strip(),
                "start_ms": int(w.get("start_ms", 0)),
                "end_ms": int(w.get("end_ms", w.get("start_ms", 0))),
                "probability": round(float(w.get("probability", 1.0)), 4),
            }
            seg_words.append(word_entry)
            all_words.append(word_entry)

        start_ms = int(seg.get("start_ms", seg_words[0]["start_ms"] if seg_words else 0))
        end_ms = int(seg.get("end_ms", seg_words[-1]["end_ms"] if seg_words else start_ms))
        normalized_segments.append(
            {
                "id": int(seg.get("id", idx)),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": str(seg.get("text", "")).strip(),
                "words": seg_words,
            }
        )

    computed_duration_ms = duration_ms
    if computed_duration_ms is None:
        computed_duration_ms = max((s["end_ms"] for s in normalized_segments), default=0)

    filler_events = detect_fillers(all_words)
    baseline_wps, speed_events = detect_speed_spikes(all_words)

    combined_events = sorted(
        filler_events + speed_events,
        key=lambda item: (item["t_ms"], item["type"]),
    )

    return {
        "meta": {
            "source": source,
            "duration_ms": int(computed_duration_ms),
            "language": language,
            "baseline_wps": baseline_wps,
        },
        "segments": normalized_segments,
        "events": combined_events,
    }


def transcribe_file(
    input_path: str,
    model_size: str = "base",
    device: str = "auto",
    compute_type: str = "int8",
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe an audio/video file locally with faster-whisper word timestamps."""
    media_path = Path(input_path)
    if not media_path.exists():
        raise FileNotFoundError(f"Input media file not found: {media_path}")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is required for transcription. Install it with: pip install faster-whisper"
        ) from exc

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    raw_segments, info = model.transcribe(
        str(media_path),
        word_timestamps=True,
        language=language,
    )

    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(raw_segments):
        words = []
        for w in getattr(seg, "words", None) or []:
            words.append(
                {
                    "word": w.word.strip(),
                    "start_ms": int(round(w.start * 1000)),
                    "end_ms": int(round(w.end * 1000)),
                    "probability": float(getattr(w, "probability", 1.0)),
                }
            )
        segments.append(
            {
                "id": idx,
                "start_ms": int(round(seg.start * 1000)),
                "end_ms": int(round(seg.end * 1000)),
                "text": seg.text.strip(),
                "words": words,
            }
        )

    detected_language = getattr(info, "language", None) or language or "en"
    raw_duration = getattr(info, "duration", None)
    duration_ms = int(round(raw_duration * 1000)) if raw_duration is not None else None

    return build_transcript_payload(
        segments=segments,
        source=str(media_path),
        language=detected_language,
        duration_ms=duration_ms,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the STT module."""
    parser = argparse.ArgumentParser(
        description="Transcribe speech with word timestamps and detect fillers/speed spikes."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to audio or video file to transcribe.",
    )
    parser.add_argument(
        "--output",
        default="outputs/transcript.json",
        help="Destination JSON path (default: outputs/transcript.json).",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="faster-whisper model size (default: base).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, or cuda (default: auto).",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="CTranslate2 compute type (default: int8).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional ISO language code (auto-detected if omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for stt/main.py."""
    args = parse_args(argv)
    payload = transcribe_file(
        input_path=args.input,
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"Wrote {output_path} | segments={len(payload['segments'])} "
        f"| events={len(payload['events'])} | baseline_wps={payload['meta']['baseline_wps']}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
