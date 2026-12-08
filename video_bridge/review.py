"""Converts continuous raw video/ events into:
1. Sparse, fusion-ready anomalies (outputs/video_anomalies.json) compatible with ai/fusion.py.
2. A realistic interviewer post-review (outputs/video_review.json) for the Practice Room UI.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any


def format_time_ms(t_ms: int) -> str:
    """Format milliseconds from session start as m:ss."""
    total_s = max(0, int(round(t_ms / 1000)))
    m, s = divmod(total_s, 60)
    return f"{m}:{s:02d}"


def _segment_for_time(t_ms: int, segments: list[tuple[int, str]] | None) -> str:
    """Map a timestamp to the active practice segment name."""
    if not segments:
        return "Practice"
    active = segments[0][1]
    for seg_ms, seg_name in segments:
        if t_ms >= seg_ms:
            active = seg_name
        else:
            break
    return active


def _merge_spans(
    samples: list[dict[str, Any]],
    gap_ms: int = 1200,
) -> list[dict[str, Any]]:
    """Merge consecutive timestamped samples separated by at most gap_ms."""
    if not samples:
        return []
    spans: list[dict[str, Any]] = []
    cur_start = samples[0]["t_ms"]
    cur_end = samples[0]["t_ms"]
    cur_items = [samples[0]]

    for item in samples[1:]:
        if item["t_ms"] - cur_end <= gap_ms:
            cur_end = item["t_ms"]
            cur_items.append(item)
        else:
            spans.append(
                {
                    "start_ms": cur_start,
                    "end_ms": cur_end,
                    "duration_ms": max(0, cur_end - cur_start),
                    "items": cur_items,
                }
            )
            cur_start = item["t_ms"]
            cur_end = item["t_ms"]
            cur_items = [item]

    spans.append(
        {
            "start_ms": cur_start,
            "end_ms": cur_end,
            "duration_ms": max(0, cur_end - cur_start),
            "items": cur_items,
        }
    )
    return spans


def extract_video_anomalies(
    events: list[dict[str, Any]],
    segments: list[tuple[int, str]] | None = None,
    duration_ms: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Distill raw per-frame video events into sparse anomalies + strength moments + stats."""
    sorted_events = sorted(events, key=lambda e: int(e.get("t_ms", 0)))
    max_event_ms = int(sorted_events[-1]["t_ms"]) if sorted_events else 0
    total_ms = max(duration_ms or 0, max_event_ms)

    # Determine calibration end time from calibration_complete or first non-calibrating frame.
    cal_end_ms = 0
    post_expr: list[dict[str, Any]] = []
    post_gaze: list[dict[str, Any]] = []
    all_expr: list[dict[str, Any]] = []
    looking_away_events: list[dict[str, Any]] = []

    for ev in sorted_events:
        etype = ev.get("type")
        val = ev.get("value")
        t_ms = int(ev.get("t_ms", 0))
        if not isinstance(val, dict):
            continue

        if etype == "calibration_complete" and cal_end_ms == 0:
            cal_end_ms = t_ms
        elif etype == "expression_state":
            all_expr.append({"t_ms": t_ms, **val})
            if not val.get("calibrating"):
                if cal_end_ms == 0:
                    cal_end_ms = t_ms
                post_expr.append({"t_ms": t_ms, **val})
        elif etype == "gaze_state":
            if not val.get("calibrating"):
                if cal_end_ms == 0:
                    cal_end_ms = t_ms
                post_gaze.append({"t_ms": t_ms, **val})
        elif etype == "looking_away":
            looking_away_events.append({"t_ms": t_ms, **val})

    observed_ms = max(0, total_ms - cal_end_ms) if post_expr or post_gaze else 0

    # --- Stats ---
    gaze_total = len(post_gaze)
    gaze_ok = sum(1 for g in post_gaze if not g.get("away"))
    eye_contact_pct = round((gaze_ok / gaze_total) * 100) if gaze_total else None

    reliable_expr = [e for e in post_expr if e.get("pose_reliable") is not False]
    expr_total = len(reliable_expr)
    warm_frames = sum(1 for e in reliable_expr if e.get("state") == "smile")
    tense_frames = sum(1 for e in reliable_expr if e.get("state") == "distress")
    composed_frames = sum(1 for e in reliable_expr if e.get("state") in ("smile", "neutral"))

    warm_pct = round((warm_frames / expr_total) * 100) if expr_total else None
    tense_pct = round((tense_frames / expr_total) * 100) if expr_total else None
    composed_pct = round((composed_frames / expr_total) * 100) if expr_total else None

    anomalies: list[dict[str, Any]] = []

    # 1. look_away: from video/detectors.py looking_away events (>= 0.8s)
    last_look_end_ms = -1
    for la in looking_away_events:
        dur_s = float(la.get("duration_s", 0.0))
        if dur_s < 0.8:
            continue
        end_ms = int(la["t_ms"])
        dur_ms = int(round(dur_s * 1000))
        start_ms = max(0, end_ms - dur_ms)
        if start_ms < cal_end_ms and post_gaze:
            # Skip drifts that happened entirely inside warm-up calibration.
            if end_ms <= cal_end_ms:
                continue
        last_look_end_ms = max(last_look_end_ms, end_ms)
        yaw = la.get("head_yaw_deg")
        anomalies.append(
            {
                "t_ms": start_ms,
                "duration_ms": dur_ms,
                "type": "look_away",
                "value": {
                    "direction": la.get("direction", "away"),
                    "duration_s": round(dur_s, 2),
                    "yaw_deg": round(float(yaw), 1) if yaw is not None else None,
                },
                "severity": round(min(0.9, 0.45 + dur_s * 0.1), 2),
                "segment": _segment_for_time(start_ms, segments),
                "source": "video",
            }
        )

    # Catch an unclosed trailing away span if session ended while looking away >= 1.0s.
    away_samples = [g for g in post_gaze if g.get("away")]
    for span in _merge_spans(away_samples, gap_ms=1000):
        if span["duration_ms"] >= 1000 and span["start_ms"] > last_look_end_ms:
            # Only add if not already covered by a looking_away event.
            covered = any(
                abs(a["t_ms"] - span["start_ms"]) <= 1500
                for a in anomalies
                if a["type"] == "look_away"
            )
            if not covered:
                dur_s = span["duration_ms"] / 1000.0
                yaws = [x.get("head_yaw_deg") for x in span["items"] if x.get("head_yaw_deg") is not None]
                gxs = [x.get("gaze_x") for x in span["items"] if x.get("gaze_x") is not None]
                avg_gx = sum(gxs) / len(gxs) if gxs else 0.0
                anomalies.append(
                    {
                        "t_ms": span["start_ms"],
                        "duration_ms": span["duration_ms"],
                        "type": "look_away",
                        "value": {
                            "direction": "left" if avg_gx < 0 else "right",
                            "duration_s": round(dur_s, 2),
                            "yaw_deg": round(float(sum(yaws) / len(yaws)), 1) if yaws else None,
                        },
                        "severity": round(min(0.9, 0.45 + dur_s * 0.1), 2),
                        "segment": _segment_for_time(span["start_ms"], segments),
                        "source": "video",
                    }
                )

    # 2. stress: merge sustained post-calibration distress spans (>= 1.5s or escalated)
    distress_samples = [e for e in reliable_expr if e.get("state") == "distress"]
    for span in _merge_spans(distress_samples, gap_ms=2500):
        escalated = any(bool(x.get("escalated")) for x in span["items"])
        if span["duration_ms"] >= 1500 or escalated:
            peak = max(float(x.get("distress") or 0.0) for x in span["items"])
            anomalies.append(
                {
                    "t_ms": span["start_ms"],
                    "duration_ms": max(500, span["duration_ms"]),
                    "type": "stress",
                    "value": {
                        "peak_distress": round(peak, 3),
                        "escalated": bool(escalated),
                    },
                    "severity": 0.85 if escalated else round(min(0.8, 0.5 + span["duration_ms"] / 10000.0), 2),
                    "segment": _segment_for_time(span["start_ms"], segments),
                    "source": "video",
                }
            )

    # 3. flat_delivery: long unbroken neutral stretch (>= 18s) with no smile/distress
    neutral_samples = [e for e in reliable_expr if e.get("state") == "neutral"]
    last_flat_ms = -999999
    for span in _merge_spans(neutral_samples, gap_ms=1000):
        if span["duration_ms"] >= 18000 and (span["start_ms"] - last_flat_ms) >= 30000:
            # Confirm no smile or distress frames interrupted the span.
            had_other = any(
                span["start_ms"] <= e["t_ms"] <= span["end_ms"] and e.get("state") in ("smile", "distress")
                for e in reliable_expr
            )
            if not had_other:
                last_flat_ms = span["start_ms"]
                anomalies.append(
                    {
                        "t_ms": span["start_ms"],
                        "duration_ms": span["duration_ms"],
                        "type": "flat_delivery",
                        "value": {"duration_s": round(span["duration_ms"] / 1000.0, 1)},
                        "severity": 0.35,
                        "segment": _segment_for_time(span["start_ms"], segments),
                        "source": "video",
                    }
                )

    anomalies.sort(key=lambda a: a["t_ms"])

    # --- Positive strength moments (for human debrief only; never fed to anomaly fusion) ---
    strength_moments: list[dict[str, Any]] = []
    smile_samples = [e for e in reliable_expr if e.get("state") == "smile"]
    smile_spans = [s for s in _merge_spans(smile_samples, gap_ms=1200) if s["duration_ms"] >= 2500]
    if smile_spans:
        best_smile = max(smile_spans, key=lambda s: s["duration_ms"])
        strength_moments.append(
            {
                "t_ms": best_smile["start_ms"],
                "time_label": format_time_ms(best_smile["start_ms"]),
                "segment": _segment_for_time(best_smile["start_ms"], segments),
                "kind": "strength",
                "headline": "Warm, approachable expression",
                "note": "Your smile and relaxed expression landed naturally without looking forced.",
            }
        )

    composed_spans = [s for s in _merge_spans([e for e in reliable_expr if e.get("state") != "distress"], gap_ms=1200) if s["duration_ms"] >= 8000]
    if composed_spans:
        best_comp = max(composed_spans, key=lambda s: s["duration_ms"])
        # Avoid duplicating exact same timestamp as smile moment.
        if not strength_moments or abs(best_comp["start_ms"] - strength_moments[0]["t_ms"]) > 5000:
            strength_moments.append(
                {
                    "t_ms": best_comp["start_ms"],
                    "time_label": format_time_ms(best_comp["start_ms"]),
                    "segment": _segment_for_time(best_comp["start_ms"], segments),
                    "kind": "strength",
                    "headline": "Composed on-camera presence",
                    "note": f"Held steady composure for {round(best_comp['duration_ms'] / 1000)}s while speaking.",
                }
            )

    stats = {
        "session_duration_s": round(total_ms / 1000.0, 1),
        "observed_duration_s": round(observed_ms / 1000.0, 1),
        "total_frames": len(all_expr),
        "post_cal_frames": expr_total,
        "eye_contact_pct": eye_contact_pct,
        "warm_pct": warm_pct,
        "composed_pct": composed_pct,
        "tense_pct": tense_pct,
        "look_away_count": sum(1 for a in anomalies if a["type"] == "look_away"),
        "gaze_directions": {
            d: sum(1 for a in anomalies if a["type"] == "look_away" and a["value"].get("direction") == d)
            for d in sorted({a["value"].get("direction", "aside") for a in anomalies if a["type"] == "look_away"})
        },
        "stress_count": sum(1 for a in anomalies if a["type"] == "stress"),
        "escalated_count": sum(
            1 for a in anomalies if a["type"] == "stress" and a["value"].get("escalated")
        ),
    }
    return anomalies, strength_moments, stats


def summarize_first_impression(outfit: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate raw outfit/grooming metrics into plain interviewer-ready feedback."""
    if not outfit:
        return None

    garment_info = outfit.get("garment") or {}
    garment_key = garment_info.get("garment")
    garment_label = garment_info.get("label") or garment_key
    casual = outfit.get("casual_detected")
    torso_quality = outfit.get("torso_quality")
    color_match = int(outfit.get("color_match", 70))
    formality = int(outfit.get("formality", 60))
    aura_label = (outfit.get("aura") or {}).get("label", "balanced")
    gm = outfit.get("grooming") or {}

    if torso_quality == "partial" and casual is None and not garment_key:
        return {
            "headline": "Sit back slightly so your shoulders are visible",
            "note": "Right now the camera only sees a tight face crop. Moving back a little creates a more balanced, natural interview frame.",
            "ready": False,
            "details": {
                "garment": None,
                "palette": "Framing too close to evaluate",
                "grooming": "Adjust camera distance first",
            },
        }

    notes: list[str] = []
    ready = True

    if casual and garment_key == "tank":
        ready = False
        notes.append("A sleeveless/tank top reads too casual on camera — swap to a collared shirt or structured layer.")
    elif casual and garment_key == "short sleeve top":
        notes.append("A t-shirt reads casual on video; adding a collared shirt or blazer immediately sharpens your first impression.")
    elif casual:
        notes.append("Adding a collared layer or blazer would raise formality for panel interviews.")
    elif garment_key in ("long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest"):
        notes.append(f"Your {garment_label} reads polished and interview-appropriate on camera.")
    elif formality < 55:
        notes.append("Your look leans casual — one structured layer (shirt or jacket) makes a noticeable difference.")

    if color_match >= 75:
        notes.append(f"Clean, cohesive colors with a {aura_label} presence.")
    elif outfit.get("neutral_share", 0.0) > 0.9:
        notes.append("Neutral palette looks tidy; a subtle contrast piece near the collar adds presence.")
    else:
        notes.append("Pairing one bold piece with a solid neutral (navy, charcoal, white) will calm the frame.")

    if gm.get("hair_tidy") is False:
        notes.append("Quick check: smooth loose strands around the forehead before going live.")
    elif gm.get("shine_ratio") is not None and gm["shine_ratio"] > 0.10:
        notes.append("Strong forehead glare from overhead light — tilting your key light or blotting helps.")

    if ready and not casual and color_match >= 70:
        headline = "Camera-ready first impression"
    elif casual:
        headline = "Framing is good; outfit reads casual"
    else:
        headline = "Solid framing with one small polish"

    return {
        "headline": headline,
        "note": " ".join(notes[:3]),
        "ready": ready,
        "details": {
            "garment": garment_label or ("casual top" if casual else "upper layer"),
            "palette": f"{aura_label.title()} · {'cohesive' if color_match >= 70 else 'mixed contrast'}",
            "grooming": (
                "Needs quick tidy"
                if gm.get("hair_tidy") is False
                else ("Watch forehead glare" if (gm.get("shine_ratio") or 0) > 0.10 else "Sharp & camera-ready")
            ),
        },
    }


def _voice_summary_note(voice_states: list[dict[str, Any]] | None) -> tuple[str | None, dict[str, Any] | None]:
    """Summarize live voice delivery in plain English without exposing raw DSP numbers."""
    if not voice_states:
        return None, None
    live = [v for v in voice_states if not v.get("calibrating")]
    if len(live) < 3:
        return None, None

    ratios = [v["energy_ratio"] for v in live if v.get("energy_ratio") is not None]
    paces = [v["pace_peaks_per_s"] for v in live if v.get("pace_peaks_per_s") is not None]
    pauses = [v.get("recent_pauses_10s", 0) for v in live]

    avg_ratio = sum(ratios) / len(ratios) if ratios else 1.0
    avg_pace = sum(paces) / len(paces) if paces else 3.0
    avg_pauses = sum(pauses) / len(pauses) if pauses else 0.0

    if avg_ratio >= 0.85 and 2.0 <= avg_pace <= 4.6 and avg_pauses < 1.8:
        return "Steady vocal energy and natural speaking pace — you sounded assured.", {
            "kind": "strength",
            "avg_energy_ratio": round(avg_ratio, 2),
            "avg_pace": round(avg_pace, 2),
        }
    if avg_ratio < 0.72:
        return "Your volume faded below your warm-up level — projecting through the end of each sentence keeps authority.", {
            "kind": "improvement",
            "title": "Keep vocal volume steady to the end of sentences",
            "interviewer_note": "Your voice softened noticeably compared to your warm-up baseline, which can make solid points sound less certain.",
            "next_move": "Finish your final three words at the same volume you started the sentence.",
        }
    if avg_pace > 4.7:
        return "Your speaking pace sped up under pressure — slowing slightly gives the interviewer time to absorb key details.", {
            "kind": "improvement",
            "title": "Slow down slightly on complex points",
            "interviewer_note": "Your cadence accelerated mid-answer, which often reads as rushing past a detail.",
            "next_move": "Take a silent half-beat breath between the context and your outcome.",
        }
    return None, None


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _maybe_polish_with_llm(
    review: dict[str, Any],
    anomalies: list[dict[str, Any]],
    *,
    llm_provider: str | None = None,
) -> dict[str, Any]:
    """Optionally polish overall_impression & improvements using ILMU / Gemini / LLM env credentials."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    explicit_llm_key = (os.getenv("LLM_API_KEY") or "").strip()
    ilmu_key = (os.getenv("ILMU_API_KEY") or "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not explicit_llm_key and not ilmu_key and not gemini_key:
        return review

    compact = {
        "stats": review["stats"],
        "first_impression": review["first_impression"]["note"] if review.get("first_impression") else None,
        "anomalies": [
            {
                "time": format_time_ms(a["t_ms"]),
                "segment": a["segment"],
                "type": a["type"],
                "duration_s": round(a["duration_ms"] / 1000.0, 1),
                "value": a["value"],
            }
            for a in anomalies[:8]
        ],
        "draft_strengths": review["strengths"],
        "draft_improvements": review["improvements"],
    }
    prompt = (
        "You are a thoughtful, encouraging hiring manager giving a brief post-interview debrief "
        "about a candidate's on-camera presence and delivery. Never invent timestamps or facts not in the data. "
        "Keep language natural, specific, and practical — no numeric scores.\n\n"
        f"Session observations JSON:\n{json.dumps(compact)}\n\n"
        'Return JSON with keys:\n'
        '{"overall_impression": "2-3 concise sentences", '
        '"improvements": [{"title": "...", "interviewer_note": "...", "next_move": "..."}]}'
    )

    def _call_openai_compat(
        key: str, model: str, base_url: str, *, timeout_s: float = 6
    ) -> dict[str, Any] | None:
        body = json.dumps(
            {
                "model": model,
                "temperature": 0.3,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Respond with valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        out = json.loads(_strip_json_fences(payload["choices"][0]["message"]["content"]))
        return out if isinstance(out, dict) else None

    def _call_gemini_review(key: str, model: str) -> dict[str, Any] | None:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "temperature": 0.3,
                    "maxOutputTokens": 450,
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        cands = payload.get("candidates") or []
        if not cands:
            return None
        parts = ((cands[0].get("content") or {}).get("parts")) or []
        text = "".join(str(p.get("text") or "") for p in parts).strip()
        if not text:
            return None
        out = json.loads(_strip_json_fences(text))
        return out if isinstance(out, dict) else None

    parsed: dict[str, Any] | None = None
    if explicit_llm_key:
        model = (os.getenv("LLM_MODEL") or "gpt-4o-mini").strip()
        base_url = (os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1").strip()
        try:
            parsed = (
                _call_gemini_review(explicit_llm_key, model)
                if model.lower().startswith("gemini")
                else _call_openai_compat(explicit_llm_key, model, base_url)
            )
        except Exception:
            parsed = None
    else:
        chosen = str(llm_provider or "").strip().lower()
        if chosen not in ("gemini", "ilmu"):
            chosen = "ilmu" if ilmu_key else "gemini"
        ilmu_model = (os.getenv("ILMU_FAST_MODEL") or os.getenv("ILMU_MODEL") or "ilmu-glm-5.3-flash").strip()
        ilmu_base = (os.getenv("ILMU_BASE_URL") or "https://api.ilmu.ai/v1").strip()
        gemini_model = (
            os.getenv("LLM_MODEL")
            or os.getenv("GEMINI_FAST_MODEL")
            or "gemini-2.5-flash-lite"
        ).strip()

        order = ("gemini", "ilmu") if chosen == "gemini" else ("ilmu", "gemini")
        for prov in order:
            try:
                if prov == "ilmu" and ilmu_key:
                    parsed = _call_openai_compat(ilmu_key, ilmu_model, ilmu_base, timeout_s=8)
                elif prov == "gemini" and gemini_key:
                    parsed = _call_gemini_review(gemini_key, gemini_model)
                if isinstance(parsed, dict):
                    break
            except Exception:
                parsed = None

    try:
        if isinstance(parsed, dict):
            if isinstance(parsed.get("overall_impression"), str) and parsed["overall_impression"].strip():
                review["overall_impression"] = parsed["overall_impression"].strip()
            if isinstance(parsed.get("improvements"), list) and parsed["improvements"]:
                cleaned = [
                    {
                        "title": str(item.get("title", "")).strip(),
                        "interviewer_note": str(item.get("interviewer_note", "")).strip(),
                        "next_move": str(item.get("next_move", "")).strip(),
                    }
                    for item in parsed["improvements"][:2]
                    if isinstance(item, dict) and item.get("title") and item.get("interviewer_note")
                ]
                if cleaned:
                    review["improvements"] = cleaned
            review["review_backend"] = "llm_interviewer"
    except Exception:
        pass

    return review


def build_interviewer_review(
    events: list[dict[str, Any]],
    segments: list[tuple[int, str]] | None = None,
    outfit: dict[str, Any] | None = None,
    voice_states: list[dict[str, Any]] | None = None,
    duration_ms: int | None = None,
    use_llm: bool = True,
    llm_provider: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build a human interviewer debrief + sparse fusion-ready anomalies list."""
    anomalies, strength_moments, stats = extract_video_anomalies(
        events=events, segments=segments, duration_ms=duration_ms
    )
    first_impression = summarize_first_impression(outfit)
    voice_note, voice_info = _voice_summary_note(voice_states)

    eye_pct = stats["eye_contact_pct"]
    composed_pct = stats["composed_pct"]
    warm_pct = stats["warm_pct"]
    look_count = stats["look_away_count"]
    stress_count = stats["stress_count"]
    escalated_count = stats["escalated_count"]

    strengths: list[str] = []
    improvements: list[dict[str, Any]] = []

    if stats["post_cal_frames"] < 4:
        overall = (
            "This session ended right after warm-up before enough live speaking time was observed "
            "for a full debrief. Run a 20–30 second answer next time and Unpause will review your "
            "eye contact, composure, and key moments."
        )
        if first_impression and first_impression["ready"]:
            strengths.append("Camera framing and first-impression setup looked clean.")
    else:
        # Strengths
        if eye_pct is not None and eye_pct >= 80:
            strengths.append(
                f"Steady eye-line with the camera ({eye_pct}% of the session), which makes answers feel direct and confident."
            )
        if composed_pct is not None and composed_pct >= 80:
            strengths.append(
                "Composed, steady facial presence — you didn't look flustered even while thinking."
            )
        if warm_pct is not None and warm_pct >= 12:
            strengths.append(
                "Natural warmth at key moments — your expression felt engaged rather than stiff."
            )
        if voice_info and voice_info.get("kind") == "strength" and voice_note:
            strengths.append(voice_note)
        if first_impression and first_impression["ready"] and not outfit.get("casual_detected"):
            strengths.append("Clean framing and interview-appropriate presentation.")

        # Prioritized improvements (max 2)
        if stress_count > 0:
            stress_items = [a for a in anomalies if a["type"] == "stress"]
            first_t = format_time_ms(stress_items[0]["t_ms"])
            if escalated_count > 0:
                improvements.append(
                    {
                        "title": "Soften brow & jaw tension under pressure",
                        "interviewer_note": (
                            f"Around {first_t} visible strain showed around your brows and jaw while concentrating. "
                            "Even when you're thinking carefully, tight brows on a webcam often read as stress or hesitation."
                        ),
                        "next_move": "Drop your shoulders and exhale slowly through your nose before delivering your next sentence.",
                    }
                )
            else:
                improvements.append(
                    {
                        "title": "Keep your face relaxed when searching for an answer",
                        "interviewer_note": (
                            f"Brief tension showed up around {first_t}. A neutral thinking pause reads much stronger than furrowed brows."
                        ),
                        "next_move": "Unclench your jaw during pauses, then re-open with a calm takeaway.",
                    }
                )

        if look_count > 0:
            look_items = [a for a in anomalies if a["type"] == "look_away"]
            longest = max(look_items, key=lambda a: a["duration_ms"])
            first_t = format_time_ms(look_items[0]["t_ms"])
            direction = longest["value"].get("direction", "aside")
            dur_s = longest["value"].get("duration_s", round(longest["duration_ms"] / 1000.0, 1))
            phrase = "Once" if look_count == 1 else f"{look_count} times"

            if direction == "down":
                imp_title = "Lift your eyes back from notes/screen to the camera"
                imp_note = (
                    f"{phrase} your gaze dropped down (up to {dur_s}s around {first_t}). "
                    "Glancing down at notes or the lower screen is fine, but finishing your point while looking at the lens sounds far more assured."
                )
                imp_move = "Glance down briefly if needed, then raise your eyes to the camera before delivering your conclusion."
            elif direction == "up":
                imp_title = "Return to the camera lens after thinking glances"
                imp_note = (
                    f"{phrase} your eyes drifted upward while thinking (up to {dur_s}s around {first_t}). "
                    "Returning straight to the lens right as you answer keeps the interviewer engaged."
                )
                imp_move = "Take half a beat to think, then re-anchor on the lens before you start the next point."
            elif direction == "off-frame":
                imp_title = "Stay centered in the camera frame"
                imp_note = (
                    f"{phrase} your face shifted out of frame (up to {dur_s}s around {first_t}). "
                    "Staying centered keeps your presence steady on video calls."
                )
                imp_move = "Center your shoulders in the frame and leave enough room so leaning slightly doesn't crop you out."
            else:
                imp_title = "Re-anchor to the camera lens after side glances"
                imp_note = (
                    f"{phrase} your gaze drifted {direction} (up to {dur_s}s around {first_t}). "
                    "Glancing aside to recall details is normal, but landing the end of your point on-camera makes you sound much more decisive."
                )
                imp_move = "Look aside briefly if you need to think, then bring your eyes back to the lens before stating your result."

            improvements.append(
                {
                    "title": imp_title,
                    "interviewer_note": imp_note,
                    "next_move": imp_move,
                }
            )

        if voice_info and voice_info.get("kind") == "improvement" and len(improvements) < 2:
            improvements.append(
                {
                    "title": voice_info["title"],
                    "interviewer_note": voice_info["interviewer_note"],
                    "next_move": voice_info["next_move"],
                }
            )

        if first_impression and not first_impression["ready"] and len(improvements) < 2:
            improvements.append(
                {
                    "title": first_impression["headline"],
                    "interviewer_note": first_impression["note"],
                    "next_move": "Adjust your camera distance or add one structured top layer before your next round.",
                }
            )

        if any(a["type"] == "flat_delivery" for a in anomalies) and len(improvements) < 2:
            improvements.append(
                {
                    "title": "Add small facial micro-expressions on key points",
                    "interviewer_note": (
                        "Your face stayed completely static for a long stretch. On a video call, a completely still expression can read as low energy."
                    ),
                    "next_move": "Give a brief smile when opening your answer and let your expression lift on the outcome.",
                }
            )

        # Build overall impression prose
        if not anomalies and (eye_pct is None or eye_pct >= 82):
            overall = (
                "Strong, composed camera presence throughout. You held steady eye contact and stayed "
                "relaxed without rushing or showing visible strain — the kind of delivery that lets "
                "interviewers focus purely on your substance."
            )
        elif stress_count > 0 and look_count > 0:
            overall = (
                "You started composed, with a couple of moments where concentration tension and off-camera "
                "glances appeared together. Tightening up how you re-anchor after a thinking pause will "
                "immediately make your delivery feel calmer and more authoritative."
            )
        elif look_count > 0:
            overall = (
                "Your facial composure stayed steady, though your eye contact drifted off-camera during "
                "thinking moments. Bringing your gaze back to the lens right as you land your main point "
                "will make your answers land with more conviction."
            )
        elif stress_count > 0:
            overall = (
                "Your eye contact stayed solid, though visible tension showed in your brow and jaw when "
                "working through tougher moments. Softening that resting tension during pauses will keep "
                "you looking as confident as your answers."
            )
        else:
            overall = (
                "Steady, calm presence on camera with solid focus throughout the session. Adding a touch "
                "more vocal and facial emphasis on your key outcomes will elevate good answers into memorable ones."
            )

    # Timeline moments (chronological, up to 6 items)
    timeline: list[dict[str, Any]] = []
    for a in anomalies:
        if a["type"] == "look_away":
            dur_s = a["value"].get("duration_s", round(a["duration_ms"] / 1000.0, 1))
            direction = a["value"].get("direction", "aside")
            if direction == "down":
                headline = f"Glanced down away from camera ({dur_s}s)"
                note = "Lift your eyes back to the lens as you land your main point."
            elif direction == "up":
                headline = f"Looked up while thinking ({dur_s}s)"
                note = "Return to the lens right as you begin your next sentence."
            elif direction == "off-frame":
                headline = f"Moved out of camera frame ({dur_s}s)"
                note = "Keep yourself centered so the interviewer stays connected."
            else:
                headline = f"Eye contact drifted {direction} ({dur_s}s)"
                note = "Re-anchor back to the lens before finishing your takeaway."
            timeline.append(
                {
                    "t_ms": a["t_ms"],
                    "time_label": format_time_ms(a["t_ms"]),
                    "segment": a["segment"],
                    "kind": "concern",
                    "headline": headline,
                    "note": note,
                }
            )
        elif a["type"] == "stress":
            timeline.append(
                {
                    "t_ms": a["t_ms"],
                    "time_label": format_time_ms(a["t_ms"]),
                    "segment": a["segment"],
                    "kind": "concern",
                    "headline": (
                        "High brow & jaw tension" if a["value"].get("escalated") else "Visible concentration tension"
                    ),
                    "note": "Relax the jaw and exhale slowly before continuing.",
                }
            )
        elif a["type"] == "flat_delivery":
            timeline.append(
                {
                    "t_ms": a["t_ms"],
                    "time_label": format_time_ms(a["t_ms"]),
                    "segment": a["segment"],
                    "kind": "concern",
                    "headline": "Expression stayed flat for a long stretch",
                    "note": "Brief micro-expressions or a small opening smile keep energy up on camera.",
                }
            )

    timeline.extend(strength_moments)
    timeline.sort(key=lambda m: m["t_ms"])
    timeline = timeline[:6]

    if not strengths and stats["post_cal_frames"] >= 4:
        strengths.append("Completed a full session with continuous baseline tracking.")

    review: dict[str, Any] = {
        "overall_impression": overall,
        "first_impression": first_impression,
        "strengths": strengths[:3],
        "improvements": improvements[:2],
        "timeline_moments": timeline,
        "stats": stats,
        "fusion_ready": {
            "anomalies_count": len(anomalies),
            "compatible_with": "ai/fusion.py",
            "event_types": sorted({a["type"] for a in anomalies}),
        },
        "review_backend": "local_interviewer",
    }

    if use_llm and stats["post_cal_frames"] >= 4:
        review = _maybe_polish_with_llm(review, anomalies, llm_provider=llm_provider)

    return review, anomalies
