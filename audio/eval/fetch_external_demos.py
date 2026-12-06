"""Fetch lightweight 16 kHz mono .wav external voice clips for generalization testing.

Uses Python stdlib + Hugging Face Dataset Viewer REST API + PyAV (`av`) without
installing `datasets` or `torchcodec`. Saves outputs under `audio/eval/external_demos/`
(gitignored via `audio/.gitignore`).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import av
import numpy as np

SAMPLE_RATE_HZ = 16000
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "external_demos"
USER_AGENT = "unpause-audio-eval/1.0"
HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
HF_SPLITS_ENDPOINT = "https://datasets-server.huggingface.co/splits"

_FILLER_RE = re.compile(r"\b(?:um+|uh+|er+|erm|ah+|hmm)\b|\{F\b|\[[^\]]*\+[^\]]*\]", re.IGNORECASE)


def _http_get_bytes(url: str, timeout_s: float = 25.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _http_get_json(url: str, timeout_s: float = 20.0) -> dict[str, Any]:
    return json.loads(_http_get_bytes(url, timeout_s=timeout_s).decode("utf-8"))


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    length: int = 40,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Query Hugging Face Dataset Viewer `/rows` endpoint."""
    params = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": int(offset),
            "length": int(length),
        }
    )
    data = _http_get_json(f"{HF_ROWS_ENDPOINT}?{params}")
    return list(data.get("rows", []))


def decode_audio_to_16k_mono_i16(
    raw_bytes: bytes,
    max_duration_s: float | None = None,
    start_offset_s: float = 0.0,
) -> np.ndarray:
    """Decode WAV/FLAC/MP3 bytes and resample to 16 kHz mono int16 via PyAV."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE_HZ)
    chunks: list[np.ndarray] = []
    start_sample = max(0, int(round(start_offset_s * SAMPLE_RATE_HZ)))
    end_sample = (
        start_sample + max(1, int(round(max_duration_s * SAMPLE_RATE_HZ)))
        if max_duration_s is not None
        else None
    )
    total_collected = 0

    with av.open(io.BytesIO(raw_bytes)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in downloaded bytes")
        for frame in container.decode(audio_stream):
            for out_fr in resampler.resample(frame):
                arr = out_fr.to_ndarray().astype(np.int16, copy=False).reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)
                    total_collected += int(arr.size)
            if end_sample is not None and total_collected >= end_sample:
                break

        if end_sample is None or total_collected < end_sample:
            for out_fr in resampler.resample(None):
                arr = out_fr.to_ndarray().astype(np.int16, copy=False).reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)

    if not chunks:
        return np.zeros(0, dtype=np.int16)
    pcm = np.concatenate(chunks)
    if end_sample is not None:
        return pcm[start_sample:end_sample]
    return pcm[start_sample:]


def write_wav_16k_mono_i16(path: Path, samples_i16: np.ndarray) -> float:
    """Write 16 kHz mono int16 PCM `.wav` and return duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.asarray(samples_i16, dtype=np.int16).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm.tobytes())
    return float(pcm.size / float(SAMPLE_RATE_HZ))


def concat_with_gaps(clips: list[np.ndarray], gap_ms: int) -> np.ndarray:
    """Join int16 clips sequentially separated by exact zero-sample silence gaps."""
    if not clips:
        return np.zeros(0, dtype=np.int16)
    gap_samples = int(round(max(0, gap_ms) * SAMPLE_RATE_HZ / 1000.0))
    gap = np.zeros(gap_samples, dtype=np.int16)
    parts: list[np.ndarray] = []
    for idx, clip in enumerate(clips):
        if idx > 0 and gap.size > 0:
            parts.append(gap)
        parts.append(clip)
    return np.concatenate(parts)


def _download_row_audio(row: dict[str, Any]) -> np.ndarray:
    audio_field = row.get("audio")
    if isinstance(audio_field, list) and audio_field:
        src = audio_field[0].get("src")
    elif isinstance(audio_field, dict):
        src = audio_field.get("src")
    else:
        src = None
    if not src:
        raise ValueError("Missing audio[0].src in HF dataset row")
    raw = _http_get_bytes(str(src), timeout_s=30.0)
    return decode_audio_to_16k_mono_i16(raw)


def _prepare_disfluency_clip(out_dir: Path) -> dict[str, Any]:
    """Clip 1: `disfluency_speech_fillers.wav` from `amaai-lab/DisfluencySpeech`."""
    dataset = "amaai-lab/DisfluencySpeech"
    config, split = "default", "test"
    selected_clips: list[np.ndarray] = []
    selected_rows: list[int] = []
    annotated_parts: list[str] = []
    verbatim_parts: list[str] = []

    target_min_samples = int(22.0 * SAMPLE_RATE_HZ)
    target_max_samples = int(25.5 * SAMPLE_RATE_HZ)
    gap_samples = int(0.25 * SAMPLE_RATE_HZ)
    running_samples = 0

    for offset in (0, 40, 80):
        rows = fetch_hf_rows(dataset=dataset, config=config, split=split, length=40, offset=offset)
        if not rows:
            break
        for item in rows:
            row_idx = int(item.get("row_idx", 0))
            row = item["row"]
            ann = str(row.get("transcript_annotated", ""))
            verb = str(row.get("transcript_a", "")).strip()
            if not _FILLER_RE.search(ann) and not _FILLER_RE.search(verb):
                continue
            pcm = _download_row_audio(row)
            if pcm.size < int(1.0 * SAMPLE_RATE_HZ):
                continue
            added = pcm.size + (gap_samples if selected_clips else 0)
            if selected_clips and (running_samples + added) > target_max_samples and running_samples >= target_min_samples:
                break
            selected_clips.append(pcm)
            selected_rows.append(row_idx)
            annotated_parts.append(ann.strip())
            verbatim_parts.append(verb)
            running_samples += added
            if running_samples >= target_min_samples:
                break
        if running_samples >= target_min_samples:
            break

    if not selected_clips:
        raise RuntimeError("No DisfluencySpeech utterances with explicit fillers found.")

    stitched = concat_with_gaps(selected_clips, gap_ms=250)
    if stitched.size > target_max_samples:
        stitched = stitched[:target_max_samples]
    out_path = out_dir / "disfluency_speech_fillers.wav"
    dur_s = write_wav_16k_mono_i16(out_path, stitched)

    return {
        "clip": out_path.name,
        "path": str(out_path),
        "status": "ok",
        "source": f"{dataset} ({config}/{split})",
        "duration_s": round(dur_s, 2),
        "row_indices": selected_rows,
        "reference_transcript_annotated": " | ".join(annotated_parts),
        "reference_transcript": " ".join(verbatim_parts),
    }


def _prepare_librispeech_clips(out_dir: Path) -> list[dict[str, Any]]:
    """Clips 2 & 3: 2 distinct speakers from `openslr/librispeech_asr` (clean/test)."""
    dataset = "openslr/librispeech_asr"
    config, split = "clean", "test"

    by_speaker: dict[Any, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for offset in (0, 40, 80):
        rows = fetch_hf_rows(dataset=dataset, config=config, split=split, length=40, offset=offset)
        if not rows:
            break
        for item in rows:
            row_idx = int(item.get("row_idx", 0))
            row = item["row"]
            spk = row.get("speaker_id")
            if spk is not None:
                by_speaker[spk].append((row_idx, row))
        ready_speakers = [spk for spk, items in by_speaker.items() if len(items) >= 3]
        if len(ready_speakers) >= 2:
            break

    speaker_candidates = sorted(by_speaker.items(), key=lambda kv: len(kv[1]), reverse=True)
    if len(speaker_candidates) < 2:
        raise RuntimeError("Fewer than 2 speakers found in openslr/librispeech_asr sample.")

    results: list[dict[str, Any]] = []
    targets = [
        ("librispeech_speaker_a.wav", speaker_candidates[0]),
        ("librispeech_speaker_b.wav", speaker_candidates[1]),
    ]
    target_min_samples = int(20.0 * SAMPLE_RATE_HZ)
    target_max_samples = int(25.0 * SAMPLE_RATE_HZ)
    gap_samples = int(0.30 * SAMPLE_RATE_HZ)

    for filename, (spk_id, items) in targets:
        clips: list[np.ndarray] = []
        row_ids: list[int] = []
        utt_ids: list[str] = []
        texts: list[str] = []
        running = 0

        for row_idx, row in items:
            pcm = _download_row_audio(row)
            if pcm.size == 0:
                continue
            added = pcm.size + (gap_samples if clips else 0)
            if clips and (running + added) > target_max_samples and running >= target_min_samples:
                break
            clips.append(pcm)
            row_ids.append(row_idx)
            utt_ids.append(str(row.get("id", row_idx)))
            texts.append(str(row.get("text", "")).strip())
            running += added
            if running >= target_min_samples and len(clips) >= 2:
                break

        stitched = concat_with_gaps(clips, gap_ms=300)
        if stitched.size > target_max_samples:
            stitched = stitched[:target_max_samples]
        out_path = out_dir / filename
        dur_s = write_wav_16k_mono_i16(out_path, stitched)

        results.append(
            {
                "clip": out_path.name,
                "path": str(out_path),
                "status": "ok",
                "source": f"{dataset} ({config}/{split})",
                "speaker_id": spk_id,
                "utterance_ids": utt_ids,
                "row_indices": row_ids,
                "duration_s": round(dur_s, 2),
                "reference_transcript": " ".join(texts),
            }
        )
    return results


def _prepare_podcast_clip_optional(out_dir: Path) -> dict[str, Any]:
    """Clip 4 (best-effort optional): 25s slice from `ylacombe/podcast_fillers_by_license`."""
    dataset = "ylacombe/podcast_fillers_by_license"
    out_path = out_dir / "podcast_natural.wav"
    try:
        splits_data = _http_get_json(f"{HF_SPLITS_ENDPOINT}?dataset={urllib.parse.quote(dataset)}")
        splits = splits_data.get("splits", [])
        if not splits:
            raise RuntimeError("No splits listed by Dataset Viewer")

        last_err: Exception | None = None
        for sp in splits:
            cfg = str(sp.get("config", "default"))
            split_name = str(sp.get("split", "train"))
            try:
                rows = fetch_hf_rows(dataset=dataset, config=cfg, split=split_name, length=5, offset=0)
            except Exception as exc:
                last_err = exc
                continue
            for item in rows:
                row = item["row"]
                audio_field = row.get("audio")
                src = (
                    audio_field[0].get("src")
                    if isinstance(audio_field, list) and audio_field
                    else (audio_field.get("src") if isinstance(audio_field, dict) else None)
                )
                if not src:
                    continue
                raw = _http_get_bytes(str(src), timeout_s=30.0)
                pcm = decode_audio_to_16k_mono_i16(raw, max_duration_s=25.0, start_offset_s=30.0)
                if pcm.size < int(10.0 * SAMPLE_RATE_HZ):
                    pcm = decode_audio_to_16k_mono_i16(raw, max_duration_s=25.0, start_offset_s=0.0)
                dur_s = write_wav_16k_mono_i16(out_path, pcm)
                return {
                    "clip": out_path.name,
                    "path": str(out_path),
                    "status": "ok",
                    "source": f"{dataset} ({cfg}/{split_name})",
                    "row_indices": [int(item.get("row_idx", 0))],
                    "duration_s": round(dur_s, 2),
                    "reference_transcript": str(row.get("text", row.get("transcript", ""))).strip(),
                }
        raise RuntimeError(f"No playable rows returned ({last_err})")
    except Exception as exc:
        print(f"[WARN] Optional Clip 4 ({dataset}) unavailable; skipping cleanly: {exc}", file=sys.stderr)
        return {
            "clip": out_path.name,
            "path": None,
            "status": "skipped",
            "source": dataset,
            "reason": str(exc),
        }


def fetch_all(out_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, Any]] = []
    clips.append(_prepare_disfluency_clip(out_dir))
    clips.extend(_prepare_librispeech_clips(out_dir))
    clips.append(_prepare_podcast_clip_optional(out_dir))

    metadata = {"sample_rate_hz": SAMPLE_RATE_HZ, "channels": 1, "clips": clips}
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== EXTERNAL DEMO CLIPS PREPARED ===")
    for c in clips:
        if c["status"] == "ok":
            print(f"  [OK]   {c['clip']:<30} | {c['duration_s']:5.1f}s | {c['source']}")
        else:
            print(f"  [SKIP] {c['clip']:<30} | {c['source']} ({c.get('reason', 'unavailable')})")
    print(f"Metadata written to {meta_path}")
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download & normalize lightweight 16 kHz mono .wav external voice demos."
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Destination directory inside audio/eval/external_demos.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fetch_all(Path(args.output_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
