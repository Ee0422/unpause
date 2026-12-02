"""Signal fusion and root-cause analysis -> outputs/diagnosis.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure imports work whether run as `python ai/main.py` or `python -m ai.main`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ai.fusion import (
    cluster_anomalies,
    infer_scenario,
    load_signal_events,
    load_transcript,
)
from ai.llm import diagnose_cluster, verify_followup_answer


def _no_anomaly_payload(mode: str, scenario: str) -> dict[str, Any]:
    """Return a clean default diagnosis payload when no post-warmup stumble triggered."""
    return {
        "trigger_text": "",
        "detected_signals": [],
        "root_cause": "none",
        "diagnosis": "No significant delivery or content anomalies detected.",
        "should_interrupt_now": False,
        "verified_cleared": False,
        "feedback": {
            "nudge": "Steady delivery — keep leading with clear takeaways.",
            "follow_up_question": "",
        },
        "mode": mode,
        "inferred_scenario": scenario,
        "total_anomalies_analyzed": 0,
        "items": [],
    }


def run_pipeline(
    audio_path: str | Path,
    transcript_path: str | Path,
    video_path: str | Path | None,
    output_path: str | Path,
    context_text: str = "",
    warmup_ms: int = 20000,
    window_ms: int = 4000,
    cooldown_ms: int = 12000,
    offline: bool = False,
) -> dict[str, Any]:
    """Run signal fusion + diagnosis and write diagnosis.json."""
    audio_events, _ = load_signal_events(audio_path, default_source="audio")
    segments, stt_events = load_transcript(transcript_path)

    video_events: list[dict[str, Any]] = []
    video_found = False
    if video_path is not None:
        video_events, video_found = load_signal_events(video_path, default_source="video")

    mode = "audio_video" if video_found else "audio_only"
    all_events = sorted(audio_events + stt_events + video_events, key=lambda e: e["t_ms"])

    full_transcript_text = " ".join(seg.get("text", "") for seg in segments).strip()
    scenario = infer_scenario(context_text=context_text, transcript_text=full_transcript_text)

    clusters = cluster_anomalies(
        events=all_events,
        segments=segments,
        warmup_ms=warmup_ms,
        window_ms=window_ms,
        cooldown_ms=cooldown_ms,
    )

    if not clusters:
        payload = _no_anomaly_payload(mode=mode, scenario=scenario)
    else:
        diagnosed_items = [
            diagnose_cluster(
                cluster,
                scenario=scenario,
                context_text=context_text,
                offline=offline,
            )
            for cluster in clusters
        ]
        latest = diagnosed_items[-1]
        payload = {
            "trigger_text": latest["trigger_text"],
            "detected_signals": latest["detected_signals"],
            "root_cause": latest["root_cause"],
            "diagnosis": latest["diagnosis"],
            "should_interrupt_now": latest["should_interrupt_now"],
            "verified_cleared": latest["verified_cleared"],
            "feedback": latest["feedback"],
            "mode": mode,
            "inferred_scenario": scenario,
            "total_anomalies_analyzed": len(diagnosed_items),
            "items": diagnosed_items,
        }

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


def generate_demo_inputs(outputs_dir: Path) -> tuple[Path, Path, Path]:
    """Generate realistic mock inputs in outputs/ for standalone testing."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    audio_path = outputs_dir / "audio_features.json"
    transcript_path = outputs_dir / "transcript.json"
    video_path = outputs_dir / "video_features.json"

    audio_events = [
        # During personal baseline warmup (<20s) -> ignored by fusion
        {"t_ms": 6500, "type": "long_pause", "value": 900, "source": "audio"},
        # Isolated signal on confident speech -> ignored by multi-signal gating
        {"t_ms": 21200, "type": "volume_drop", "value": -0.8, "source": "audio"},
        # Multi-signal stumble around 26s -> triggers diagnosis
        {"t_ms": 26100, "type": "long_pause", "value": 1240, "source": "audio"},
        {"t_ms": 27400, "type": "volume_drop", "value": -1.9, "source": "audio"},
    ]

    video_events = [
        {"t_ms": 27600, "type": "look_away", "value": 1.8, "source": "video"},
    ]

    transcript_payload = {
        "meta": {
            "source": "demo_session",
            "duration_ms": 34000,
            "language": "en",
            "baseline_wps": 2.4,
        },
        "segments": [
            {
                "id": 0,
                "start_ms": 1000,
                "end_ms": 12000,
                "text": "Hi, I led the backend migration for our payment notification service last quarter.",
                "words": [],
            },
            {
                "id": 1,
                "start_ms": 20000,
                "end_ms": 24000,
                "text": "We separated read replicas from the primary cluster to cut p99 latency.",
                "words": [],
            },
            {
                "id": 2,
                "start_ms": 24800,
                "end_ms": 30200,
                "text": "And then we used that... cache sync mechanism across regions.",
                "words": [],
            },
        ],
        "events": [
            {"t_ms": 26800, "type": "filler_word", "value": "uh", "source": "stt"},
        ],
    }

    with audio_path.open("w", encoding="utf-8") as f:
        json.dump(audio_events, f, indent=2)
    with transcript_path.open("w", encoding="utf-8") as f:
        json.dump(transcript_payload, f, indent=2)
    with video_path.open("w", encoding="utf-8") as f:
        json.dump(video_events, f, indent=2)

    return audio_path, transcript_path, video_path


def _handle_verify_reply(output_path: Path, user_reply: str, offline: bool) -> None:
    """Load diagnosis.json, verify the user's follow-up reply, and save the update."""
    if not output_path.exists():
        raise FileNotFoundError(
            f"Cannot verify reply because {output_path} does not exist yet. Run ai/main.py first."
        )

    with output_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    items = payload.get("items", [])
    if not items:
        raise ValueError(f"No diagnosed items found in {output_path} to verify.")

    updated_latest = verify_followup_answer(items[-1], user_reply=user_reply, offline=offline)
    items[-1] = updated_latest
    payload["items"] = items
    payload["verified_cleared"] = updated_latest["verified_cleared"]
    payload["verification_note"] = updated_latest.get("verification_note", "")

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"Updated {output_path} | verified_cleared={payload['verified_cleared']} "
        f"| note={payload['verification_note']}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ai/main.py."""
    parser = argparse.ArgumentParser(
        description="Fuse audio/STT/video signals and generate root-cause coaching diagnosis."
    )
    parser.add_argument("--audio", default="outputs/audio_features.json", help="Audio features JSON path.")
    parser.add_argument("--transcript", default="outputs/transcript.json", help="Transcript JSON path.")
    parser.add_argument("--video", default="outputs/video_features.json", help="Optional video features JSON path.")
    parser.add_argument("--output", default="outputs/diagnosis.json", help="Output diagnosis JSON path.")
    parser.add_argument("--context", default=None, help="Optional path to resume/topic text file.")
    parser.add_argument("--context-text", default="", help="Optional inline topic/resume text.")
    parser.add_argument("--warmup-ms", type=int, default=20000, help="Personal baseline warmup duration in ms.")
    parser.add_argument("--offline", action="store_true", help="Force local heuristic without calling external LLMs.")
    parser.add_argument("--demo", action="store_true", help="Generate mock inputs in outputs/ and run pipeline.")
    parser.add_argument(
        "--verify-reply",
        default=None,
        help="Verify a follow-up answer against the latest item in diagnosis.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ai/main.py."""
    args = parse_args(argv)
    output_path = Path(args.output)

    if args.verify_reply is not None:
        _handle_verify_reply(output_path=output_path, user_reply=args.verify_reply, offline=args.offline)
        return

    context_text = args.context_text
    if args.context:
        ctx_path = Path(args.context)
        if ctx_path.exists():
            context_text = (context_text + "\n" + ctx_path.read_text(encoding="utf-8")).strip()

    if args.demo:
        audio_path, transcript_path, video_path = generate_demo_inputs(output_path.parent)
    else:
        audio_path = Path(args.audio)
        transcript_path = Path(args.transcript)
        video_path = Path(args.video) if args.video else None

    result = run_pipeline(
        audio_path=audio_path,
        transcript_path=transcript_path,
        video_path=video_path,
        output_path=output_path,
        context_text=context_text,
        warmup_ms=args.warmup_ms,
        offline=args.offline,
    )
    print(
        f"Wrote {output_path} | mode={result['mode']} | scenario={result['inferred_scenario']} "
        f"| anomalies={result['total_anomalies_analyzed']} | root_cause={result['root_cause']}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
