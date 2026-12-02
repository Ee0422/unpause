"""Multi-modal signal alignment, personal-baseline filtering, and anti-nag gating."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HEDGING_PHRASES = (
    "i think",
    "maybe",
    "kind of",
    "sort of",
    "not sure",
    "i guess",
    "probably",
    "um",
    "uh",
    "...",
)


def _to_ms(value: Any) -> int:
    """Convert numeric seconds/milliseconds conservatively when normalizing segments."""
    num = float(value)
    return int(round(num))


def load_signal_events(
    path: str | Path,
    default_source: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Load time-stamped anomaly events from JSON; returns (events, file_found)."""
    file_path = Path(path)
    if not file_path.exists():
        return [], False

    with file_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        raw_events = raw.get("events", [])
    elif isinstance(raw, list):
        raw_events = raw
    else:
        raw_events = []

    events: list[dict[str, Any]] = []
    for item in raw_events:
        if not isinstance(item, dict) or "t_ms" not in item or "type" not in item:
            continue
        events.append(
            {
                "t_ms": int(item["t_ms"]),
                "type": str(item["type"]),
                "value": item.get("value"),
                "source": str(item.get("source") or default_source),
            }
        )

    events.sort(key=lambda e: e["t_ms"])
    return events, True


def load_transcript(path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load transcript segments and optional STT events from JSON."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        raw_segments = raw.get("segments", [])
        raw_events = raw.get("events", [])
    elif isinstance(raw, list):
        raw_segments = raw
        raw_events = []
    else:
        raw_segments = []
        raw_events = []

    segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        if "start_ms" in seg:
            start_ms = _to_ms(seg["start_ms"])
        elif "start" in seg:
            start_ms = int(round(float(seg["start"]) * 1000))
        else:
            start_ms = 0

        if "end_ms" in seg:
            end_ms = _to_ms(seg["end_ms"])
        elif "end" in seg:
            end_ms = int(round(float(seg["end"]) * 1000))
        else:
            end_ms = start_ms

        segments.append(
            {
                "id": int(seg.get("id", idx)),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": str(seg.get("text", "")).strip(),
                "words": seg.get("words", []),
            }
        )

    stt_events: list[dict[str, Any]] = []
    for item in raw_events:
        if not isinstance(item, dict) or "t_ms" not in item or "type" not in item:
            continue
        stt_events.append(
            {
                "t_ms": int(item["t_ms"]),
                "type": str(item["type"]),
                "value": item.get("value"),
                "source": str(item.get("source") or "stt"),
            }
        )

    segments.sort(key=lambda s: s["start_ms"])
    stt_events.sort(key=lambda e: e["t_ms"])
    return segments, stt_events


def infer_scenario(context_text: str, transcript_text: str) -> str:
    """Infer practice scenario automatically from optional context and transcript."""
    combined = f"{context_text} {transcript_text}".lower()

    tech_hits = sum(
        1
        for kw in (
            "api",
            "cache",
            "database",
            "latency",
            "architecture",
            "algorithm",
            "microservice",
            "redis",
            "backend",
            "distributed",
            "sync",
            "deploy",
            "kubernetes",
        )
        if kw in combined
    )
    biz_hits = sum(
        1
        for kw in (
            "revenue",
            "roi",
            "margin",
            "market",
            "pricing",
            "customer",
            "arr",
            "growth",
            "kpi",
            "stakeholder",
            "investor",
        )
        if kw in combined
    )
    story_hits = sum(
        1
        for kw in (
            "conflict",
            "team",
            "learned",
            "challenge",
            "mistake",
            "deadline",
            "led",
            "mentored",
            "teammate",
            "situation",
        )
        if kw in combined
    )

    scores = {
        "technical_deep_dive": tech_hits,
        "business_qa": biz_hits,
        "storytelling": story_hits,
    }
    best_label, best_score = max(scores.items(), key=lambda pair: pair[1])
    if best_score == 0:
        return "general_interview"
    return best_label


def count_hedging_hits(text: str) -> int:
    """Count distinct hedging phrases or ellipsis pauses in text using word boundaries."""
    lowered = text.lower()
    hits = 0
    for phrase in HEDGING_PHRASES:
        if phrase == "...":
            if "..." in lowered:
                hits += 1
        elif re.search(rf"\b{re.escape(phrase)}\b", lowered):
            hits += 1
    return hits


def has_weak_content(text: str) -> bool:
    """Check whether a transcript snippet shows hedging, ellipses, or fragmented speech."""
    lowered = text.lower().strip()
    if not lowered:
        return True

    if count_hedging_hits(lowered) > 0:
        return True

    words = re.findall(r"[a-zA-Z0-9']+", lowered)
    if len(words) < 4:
        return True

    return False


def format_signal_label(event: dict[str, Any]) -> str:
    """Format an anomaly event into a concise human-readable signal badge."""
    sig_type = str(event.get("type", "unknown"))
    value = event.get("value")

    if sig_type == "long_pause" and isinstance(value, (int, float)):
        seconds = value / 1000.0 if value > 30 else float(value)
        return f"long_pause_{seconds:.1f}s"
    if sig_type == "filler_word" and value:
        return f"filler_{str(value).replace(' ', '_')}"
    if sig_type == "speed_up" and isinstance(value, (int, float)):
        return f"speed_up_{value:.2f}x"
    return sig_type


def extract_trigger_context(
    cluster_events: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    padding_ms: int = 3000,
) -> dict[str, Any]:
    """Align an anomaly cluster with nearby transcript segments."""
    min_t = min(int(e["t_ms"]) for e in cluster_events)
    max_t = max(int(e["t_ms"]) for e in cluster_events)

    window_start = max(0, min_t - padding_ms)
    window_end = max_t + padding_ms

    overlapping = [
        seg
        for seg in segments
        if seg["end_ms"] >= window_start and seg["start_ms"] <= window_end
    ]

    if not overlapping and segments:
        closest = min(
            segments,
            key=lambda seg: min(abs(seg["start_ms"] - min_t), abs(seg["end_ms"] - min_t)),
        )
        overlapping = [closest]

    trigger_text = " ".join(seg["text"] for seg in overlapping if seg.get("text")).strip()

    # Expand slightly for broader surrounding context passed to the LLM
    wide_start = max(0, min_t - padding_ms * 2)
    wide_end = max_t + padding_ms * 2
    surrounding = [
        seg["text"]
        for seg in segments
        if seg["end_ms"] >= wide_start and seg["start_ms"] <= wide_end and seg.get("text")
    ]
    surrounding_text = " ".join(surrounding).strip() or trigger_text

    seen_labels: list[str] = []
    for ev in cluster_events:
        label = format_signal_label(ev)
        if label not in seen_labels:
            seen_labels.append(label)

    sources = sorted({str(ev.get("source", "audio")) for ev in cluster_events})

    return {
        "t_ms": min_t,
        "end_ms": max_t,
        "trigger_text": trigger_text,
        "surrounding_text": surrounding_text,
        "detected_signals": seen_labels,
        "raw_types": sorted({str(ev["type"]) for ev in cluster_events}),
        "sources": sources,
    }


def cluster_anomalies(
    events: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    warmup_ms: int = 20000,
    window_ms: int = 4000,
    cooldown_ms: int = 12000,
    min_signals: int = 2,
) -> list[dict[str, Any]]:
    """Group post-warmup signals into clusters and apply multi-signal + cooldown gating."""
    post_warmup = sorted(
        (ev for ev in events if int(ev["t_ms"]) >= warmup_ms),
        key=lambda ev: int(ev["t_ms"]),
    )
    if not post_warmup:
        return []

    raw_clusters: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = [post_warmup[0]]

    for ev in post_warmup[1:]:
        if int(ev["t_ms"]) - int(current[0]["t_ms"]) <= window_ms:
            current.append(ev)
        else:
            raw_clusters.append(current)
            current = [ev]
    raw_clusters.append(current)

    qualified: list[dict[str, Any]] = []
    last_emitted_t_ms: int | None = None

    for cluster_events in raw_clusters:
        context = extract_trigger_context(cluster_events, segments)
        unique_types = set(context["raw_types"])
        weak = has_weak_content(context["trigger_text"])

        if len(unique_types) < min_signals and not (len(cluster_events) >= 1 and weak):
            continue

        if last_emitted_t_ms is not None and (context["t_ms"] - last_emitted_t_ms) < cooldown_ms:
            continue

        qualified.append(context)
        last_emitted_t_ms = context["t_ms"]

    return qualified
