"""Lightweight CLI helper to record 16 kHz mono int16 .wav eval fixtures."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE_HZ = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2


def _list_input_devices() -> int:
    import sounddevice as sd

    devices = sd.query_devices()
    print("Available audio input devices:")
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) > 0:
            print(
                f"  [{idx}] {dev['name']} "
                f"(inputs={dev['max_input_channels']}, default_sr={dev['default_samplerate']})"
            )
    return 0


def _record_one(
    fixture: dict[str, Any],
    output_dir: Path,
    duration_s: float,
    countdown_s: int,
    device: int | None,
) -> Path:
    import sounddevice as sd

    out_path = output_dir / fixture["filename"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print(f"Fixture : {fixture['id']} ({fixture['filename']})")
    print(f"Duration: {duration_s:.1f} s | Format: 16,000 Hz mono int16")
    print(f"Notes   : {fixture.get('description', '')}")
    if fixture.get("reference_transcript"):
        print(f"\nPrompt to read:\n  \"{fixture['reference_transcript']}\"")
    else:
        print("\nPrompt: Stay silent so only ambient room noise is recorded.")
    print("=" * 72)

    for sec in range(countdown_s, 0, -1):
        print(f"Starting in {sec}...", flush=True)
        time.sleep(1.0)

    recorded_chunks: list[np.ndarray] = []
    latest_rms_dbfs = -120.0
    total_samples_target = int(round(duration_s * SAMPLE_RATE_HZ))
    captured_samples = 0

    def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        nonlocal latest_rms_dbfs, captured_samples
        mono = indata[:, 0].copy()
        recorded_chunks.append(mono)
        captured_samples += int(mono.shape[0])
        f32 = mono.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(f32 * f32))) if f32.size else 0.0
        latest_rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))

    print("RECORDING...")
    t_start = time.monotonic()
    with sd.InputStream(
        samplerate=SAMPLE_RATE_HZ,
        channels=CHANNELS,
        dtype="int16",
        blocksize=512,
        device=device,
        callback=_callback,
    ):
        while captured_samples < total_samples_target:
            elapsed = time.monotonic() - t_start
            print(
                f"\rRecording: {min(elapsed, duration_s):5.1f}s / {duration_s:5.1f}s | "
                f"RMS: {latest_rms_dbfs:6.1f} dBFS",
                end="",
                flush=True,
            )
            time.sleep(0.1)

    print(f"\rRecording: {duration_s:5.1f}s / {duration_s:5.1f}s | Done!                ")
    pcm = np.concatenate(recorded_chunks)[:total_samples_target].astype(np.int16)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm.tobytes())

    print(f"Saved {out_path} ({pcm.size / SAMPLE_RATE_HZ:.2f} s)")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record 16 kHz mono int16 .wav evaluation fixtures via sounddevice."
    )
    parser.add_argument(
        "--fixture",
        default="all",
        help="Fixture ID from manifest to record, or 'all' (default: all).",
    )
    parser.add_argument(
        "--manifest",
        default="audio/eval/fixtures/manifest.template.json",
        help="Path to fixture manifest JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default="audio/eval/fixtures",
        help="Directory where recorded .wav files are saved.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration override in seconds (defaults to manifest duration_ms).",
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
        help="Countdown seconds before recording starts (default: 3).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Optional sounddevice input device index.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available input audio devices and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_devices:
        return _list_input_devices()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"ERROR: Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixtures: list[dict[str, Any]] = manifest.get("fixtures", [])

    if args.fixture != "all":
        selected = [f for f in fixtures if f["id"] == args.fixture]
        if not selected:
            valid = ", ".join(f["id"] for f in fixtures)
            print(f"ERROR: Unknown fixture '{args.fixture}'. Valid IDs: {valid}", file=sys.stderr)
            return 2
    else:
        selected = fixtures

    output_dir = Path(args.output_dir)
    for idx, fx in enumerate(selected):
        if idx > 0:
            input("\nPress Enter when ready for the next fixture...")
        dur_s = args.duration if args.duration is not None else float(fx.get("duration_ms", 18000)) / 1000.0
        _record_one(
            fixture=fx,
            output_dir=output_dir,
            duration_s=dur_s,
            countdown_s=max(0, args.countdown),
            device=args.device,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
