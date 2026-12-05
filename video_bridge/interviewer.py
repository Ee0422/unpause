"""Cost-minimized 1-on-1 interviewer, fast turn evaluator, and hiring-manager debrief.

Queries Gemini's live /v1beta/models endpoint once per API key to ensure only
currently available, non-deprecated Flash / Flash-Lite models are used, and
falls back cleanly to local heuristics when no key is configured.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
from typing import Any

# Preferred active models (ordered from fastest/lowest-cost to stronger Flash).
# Never default to deprecated gemini-2.5-flash.
FAST_MODEL_PREFERENCE = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-flash-latest",
)

REVIEW_MODEL_PREFERENCE = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-3.6-flash",
    "gemini-2.5-flash-lite",
)

DEPRECATED_MODELS = {"gemini-2.5-flash"}

_CACHE_LOCK = threading.Lock()
_DISCOVERED_MODELS: dict[str, list[str]] = {}


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        bridge_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(bridge_dir)
        load_dotenv(os.path.join(repo_root, ".env"), override=False)
        load_dotenv(os.path.join(bridge_dir, ".env"), override=False)
        load_dotenv(override=False)
    except ImportError:
        pass


def _get_api_key() -> str:
    _load_env()
    return (os.getenv("GEMINI_API_KEY") or "").strip()


def is_gemini_configured() -> bool:
    return bool(_get_api_key())


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def resolve_available_gemini_models(
    api_key: str | None = None,
    *,
    force_refresh: bool = False,
) -> list[str]:
    """Query /v1beta/models once to list active generateContent model IDs."""
    key = (api_key or _get_api_key()).strip()
    if not key:
        return []

    with _CACHE_LOCK:
        if not force_refresh and key in _DISCOVERED_MODELS:
            return list(_DISCOVERED_MODELS[key])

    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=6) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models: list[str] = []
        for item in payload.get("models", []):
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(item.get("name") or "").strip()
            if name.startswith("models/"):
                name = name[len("models/") :]
            if name and name not in DEPRECATED_MODELS:
                models.append(name)
        with _CACHE_LOCK:
            _DISCOVERED_MODELS[key] = models
        return list(models)
    except Exception:
        return []


def select_gemini_models(
    tier: str = "fast",
    *,
    available: list[str] | None = None,
    api_key: str | None = None,
) -> list[str]:
    """Return ordered candidate model IDs verified against live availability."""
    key = (api_key or _get_api_key()).strip()
    if not key and available is None:
        return []

    live = available if available is not None else resolve_available_gemini_models(key)
    live_set = {m for m in live if m not in DEPRECATED_MODELS}
    prefs = FAST_MODEL_PREFERENCE if tier == "fast" else REVIEW_MODEL_PREFERENCE

    _load_env()
    env_override = (
        os.getenv("GEMINI_FAST_MODEL" if tier == "fast" else "GEMINI_REVIEW_MODEL")
        or os.getenv("GEMINI_MODEL")
        or ""
    ).strip()

    candidates: list[str] = []
    if live_set:
        if env_override and env_override in live_set:
            candidates.append(env_override)
        for m in prefs:
            if m in live_set and m not in candidates:
                candidates.append(m)
        # Fallback to any live text flash-lite / flash model
        skip_markers = ("image", "tts", "audio", "embedding", "live", "thinking")
        for m in sorted(live_set):
            if "flash-lite" in m and not any(s in m for s in skip_markers) and m not in candidates:
                candidates.append(m)
        for m in sorted(live_set):
            if "flash" in m and not any(s in m for s in skip_markers) and m not in candidates:
                candidates.append(m)
        return candidates

    # If live discovery failed transiently (e.g. offline during unit test), return safe non-deprecated prefs
    if env_override and env_override not in DEPRECATED_MODELS:
        candidates.append(env_override)
    for m in prefs:
        if m not in candidates:
            candidates.append(m)
    return candidates


def _call_gemini_json(
    prompt: str,
    *,
    tier: str = "fast",
    timeout_s: float = 9.0,
    max_output_tokens: int = 450,
) -> dict[str, Any] | None:
    """Invoke an active Gemini model and parse JSON output; returns None on failure."""
    api_key = _get_api_key()
    if not api_key:
        return None

    candidates = select_gemini_models(tier=tier, api_key=api_key)
    if not candidates:
        return None

    body = json.dumps(
        {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.25,
                "maxOutputTokens": int(max_output_tokens),
            },
        }
    ).encode("utf-8")

    for idx, model in enumerate(candidates[:3]):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            cands = payload.get("candidates") or []
            if not cands:
                continue
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            text = "".join(str(p.get("text") or "") for p in parts).strip()
            if not text:
                continue
            parsed = json.loads(_strip_json_fences(text))
            if isinstance(parsed, dict):
                return parsed
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404) and idx == 0:
                # Refresh model list once if cached model changed.
                resolve_available_gemini_models(api_key, force_refresh=True)
            continue
        except Exception:
            continue

    return None


def extract_resume_text(
    raw_bytes: bytes | None = None,
    filename: str = "",
    pasted_text: str = "",
    max_chars: int = 1800,
) -> str:
    """Extract and compactly trim resume/job notes from PDF, TXT, or pasted text."""
    extracted = ""
    fname = (filename or "").lower()
    if raw_bytes:
        if fname.endswith(".pdf") or raw_bytes[:4] == b"%PDF":
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                pages = [p.extract_text() or "" for p in reader.pages[:6]]
                extracted = "\n".join(pages)
            except Exception:
                extracted = ""
        else:
            try:
                extracted = raw_bytes.decode("utf-8", errors="replace")
            except Exception:
                extracted = ""
    if not extracted.strip() and pasted_text:
        extracted = pasted_text

    cleaned = re.sub(r"\s+", " ", extracted).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0]
    return cleaned


def _default_questions(role: str, resume_text: str, count: int) -> list[str]:
    role_clean = (role or "").strip()
    lower = f"{role_clean} {resume_text}".lower()
    if any(k in lower for k in ("backend", "software", "engineer", "developer", "system", "api", "data")):
        pool = [
            "Walk me through a technical project you built and the hardest trade-off you had to make.",
            "Tell me about a time a system or feature failed unexpectedly — how did you diagnose and fix it?",
            "Describe a situation where you had to ship with incomplete requirements or tight deadlines.",
            "Why are you interested in this engineering role right now?",
        ]
    elif any(k in lower for k in ("product", "pm", "business", "strategy", "marketing", "analyst")):
        pool = [
            "Tell me about a product or business decision where you had to align conflicting stakeholders.",
            "Walk me through a launch or initiative that didn't hit its goal — what did you change afterward?",
            "How do you decide what to prioritize when everything feels urgent?",
            "What makes this role the right next step for you?",
        ]
    elif any(k in lower for k in ("thesis", "research", "viva", "defense", "phd", "academic")):
        pool = [
            "In two minutes, what is the core problem your work solves and why does it matter?",
            "What is the biggest limitation or assumption in your approach, and how would you address it?",
            "How does your result compare against the strongest baseline in your field?",
            "If you had six more months on this work, what would you test next?",
        ]
    else:
        pool = [
            "Tell me about a project or responsibility you're proud of — what actually changed because of your work?",
            "Tell me about a time something didn't go as planned. How did you handle it?",
            "Describe a tough decision you made without having all the information you wanted.",
            "Why this role, and what strength would you bring in the first ninety days?",
        ]
    return pool[: max(1, min(count, len(pool)))]


def generate_interview_plan(
    role: str = "",
    resume_text: str = "",
    count: int = 3,
) -> dict[str, Any]:
    """Generate 3 tailored interview questions upfront (1 compact Gemini call)."""
    count = max(1, min(int(count), 5))
    role_clean = (role or "").strip() or "General interview"
    resume_clean = (resume_text or "").strip()[:1500]
    fallback_qs = _default_questions(role_clean, resume_clean, count)

    prompt = (
        f"You are a sharp, fair hiring manager preparing a {count}-question 1-on-1 interview.\n"
        f"Role or topic: {role_clean}\n"
        f"Candidate resume / job notes: {resume_clean if resume_clean else 'None provided'}\n\n"
        f"Generate exactly {count} realistic, natural spoken interview questions tailored to this role "
        "(and specific projects/skills in the notes if provided). Keep each question concise (under 24 words), "
        "conversational, and non-cliché.\n"
        'Return JSON: {"questions": ["..."]}'
    )
    parsed = _call_gemini_json(prompt, tier="fast", timeout_s=10.0, max_output_tokens=320)
    if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list):
        qs = [str(q).strip() for q in parsed["questions"] if str(q).strip()]
        if qs:
            return {"questions": qs[:count], "role_label": role_clean, "source": "adaptive"}

    return {"questions": fallback_qs, "role_label": role_clean, "source": "standard"}


def _fallback_evaluate_fast(
    question: str,
    answer_text: str,
    delivery: dict[str, Any],
    is_followup: bool,
) -> dict[str, Any]:
    words = re.findall(r"[a-zA-Z0-9']+", answer_text or "")
    wc = len(words)
    wpm = delivery.get("wpm")
    fillers = int(delivery.get("fillers_count") or 0)
    longest_pause_ms = int(delivery.get("longest_pause_ms") or 0)
    eye_pct = delivery.get("eye_contact_pct")
    has_numbers = bool(re.search(r"\b\d+(?:%|\s*(?:ms|s|x|k|m|days|weeks|users|people))?", answer_text or "", re.I))

    if wc == 0:
        return {
            "no_speech": True,
            "headline": "We didn't hear your answer",
            "what_worked": "No speech was detected from your microphone.",
            "to_sharpen": "Check your microphone permission or input in Settings, then try again.",
            "followup_question": "",
            "spoken_response": "I didn't quite catch you there — check your microphone and give that answer another try.",
        }

    if wc < 8:
        followup = "" if is_followup else "Could you walk through a concrete example with the result?"
        spoken = "That was a bit brief to judge yet — give two or three full sentences on what you did and what changed."
        if followup:
            spoken = f"{spoken} {followup}"
        return {
            "no_speech": False,
            "headline": "Too brief to judge yet",
            "what_worked": "You kept it short, so the opening came through cleanly.",
            "to_sharpen": "Give at least two or three full sentences covering what you did and what changed.",
            "followup_question": followup,
            "spoken_response": spoken,
        }

    # Pick most helpful content + delivery observation
    if not has_numbers:
        headline = "Good context — add the concrete outcome"
        what_worked = "You explained the situation clearly in plain language."
        to_sharpen = "Close with one measurable result or concrete change so the interviewer sees your impact."
    elif wpm and wpm > 180:
        headline = "Strong substance — slow your pace slightly"
        what_worked = "You brought real specifics into the answer."
        to_sharpen = f"You spoke around {round(wpm)} words per minute — pausing for half a beat after key points will let them land."
    elif fillers >= 3:
        headline = "Clear point — tighten filler words"
        what_worked = "Your main point came through with relevant details."
        to_sharpen = "Replace filler words with a short silent breath before moving to your next sentence."
    elif longest_pause_ms >= 1800:
        headline = "Solid answer — smooth out mid-story pauses"
        what_worked = "You stayed on topic and included real details."
        to_sharpen = "Outline the takeaway first, then walk through the steps so you don't search mid-sentence."
    elif eye_pct is not None and eye_pct < 70:
        headline = "Good answer — re-anchor your gaze at the end"
        what_worked = "Your explanation was relevant and well-paced."
        to_sharpen = "Glancing aside to think is fine, just look back at the camera as you land your conclusion."
    else:
        headline = "Strong, clear answer"
        what_worked = "Well-paced, direct, and grounded in concrete details."
        to_sharpen = "Try trimming the setup by one sentence next time so your result arrives even faster."

    followup = ""
    if not is_followup:
        if not has_numbers:
            followup = "What specifically changed or improved as a result of what you did?"
        else:
            followup = "What was the toughest trade-off in that situation, and why did you choose that path?"

    spoken = f"{what_worked} {to_sharpen}"
    if followup:
        spoken = f"{spoken} Here is a follow-up: {followup}"

    return {
        "no_speech": False,
        "headline": headline,
        "what_worked": what_worked,
        "to_sharpen": to_sharpen,
        "followup_question": followup,
        "spoken_response": spoken,
    }


def evaluate_answer_fast(
    question: str,
    answer_text: str,
    delivery: dict[str, Any] | None = None,
    role: str = "",
    is_followup: bool = False,
) -> dict[str, Any]:
    """Return instant fast Content + Delivery feedback + 1 probing follow-up."""
    deliv = delivery or {}
    text = (answer_text or "").strip()
    words = re.findall(r"[a-zA-Z0-9']+", text)
    fallback = _fallback_evaluate_fast(question, text, deliv, is_followup=is_followup)
    if len(words) < 6:
        return fallback

    compact_deliv = {
        k: v
        for k, v in {
            "wpm": deliv.get("wpm"),
            "fillers": deliv.get("fillers_count"),
            "longest_pause_s": round(deliv["longest_pause_ms"] / 1000.0, 1)
            if deliv.get("longest_pause_ms")
            else None,
            "eye_contact_pct": deliv.get("eye_contact_pct"),
        }.items()
        if v is not None
    }

    followup_rule = (
        'Set "followup_question" to "". '
        'For "spoken_response", write 1-2 warm, direct spoken sentences reacting to their answer and naming the main adjustment.'
        if is_followup
        else 'Set "followup_question" to 1 sharp, natural follow-up question probing a specific claim, gap, or missing outcome in their exact answer (under 22 words). '
        'For "spoken_response", write 2 natural spoken sentences reacting directly as a real interviewer to what they said, giving the #1 fix warmly, and smoothly leading into the follow-up (under 45 words, plain prose only).'
    )

    prompt = (
        "You are a warm, sharp 1-on-1 interviewer giving instant feedback right after a candidate finishes one answer.\n"
        f"Role: {role or 'General interview'}\n"
        f"Question asked: {question}\n"
        f"Candidate spoken answer: {text[:1200]}\n"
        f"Delivery measurements: {json.dumps(compact_deliv)}\n\n"
        "Be honest, direct, and genuinely useful so they can fix issues immediately. No fluff or generic praise.\n"
        "The transcript comes from live speech recognition; silently interpret obvious phonetic transcription slips "
        "from context (for example, 'age bridge' in hardware means 'H-bridge'), and never penalize transcription typos.\n"
        f"{followup_rule}\n"
        "Return JSON with exact keys:\n"
        '{"headline": "4-7 word verdict", "what_worked": "1 concise sentence", '
        '"to_sharpen": "1 specific sentence combining biggest content or delivery fix", '
        '"followup_question": "...", "spoken_response": "..."}'
    )
    parsed = _call_gemini_json(prompt, tier="fast", timeout_s=9.0, max_output_tokens=360)
    if isinstance(parsed, dict) and parsed.get("what_worked") and parsed.get("to_sharpen"):
        followup_out = (
            ""
            if is_followup
            else str(parsed.get("followup_question") or fallback["followup_question"]).strip()
        )
        spoken_out = str(parsed.get("spoken_response") or "").strip()
        if not spoken_out:
            spoken_out = f"{str(parsed['what_worked']).strip()} {str(parsed['to_sharpen']).strip()}"
            if followup_out:
                spoken_out = f"{spoken_out} {followup_out}"
        return {
            "no_speech": False,
            "headline": str(parsed.get("headline") or fallback["headline"]).strip(),
            "what_worked": str(parsed["what_worked"]).strip(),
            "to_sharpen": str(parsed["to_sharpen"]).strip(),
            "followup_question": followup_out,
            "spoken_response": spoken_out,
        }
    return fallback


def _fallback_debrief(
    turns: list[dict[str, Any]],
    audio_summary: dict[str, Any] | None,
    video_review: dict[str, Any] | None,
) -> dict[str, Any]:
    per_q: list[dict[str, Any]] = []
    for t in turns:
        fb = t.get("feedback") or {}
        ans = (t.get("answer_text") or "").strip()
        deliv = t.get("delivery") or {}
        tags: list[str] = []
        if len(ans.split()) >= 25:
            tags.append("Full response")
        elif ans:
            tags.append("Brief response")
        if deliv.get("wpm"):
            w = round(float(deliv["wpm"]))
            tags.append("Rushed pace" if w > 180 else ("Slow pace" if w < 105 else "Steady pace"))
        if deliv.get("eye_contact_pct") is not None:
            tags.append("Steady eye contact" if deliv["eye_contact_pct"] >= 80 else "Drifted off-camera")
        per_q.append(
            {
                "question": t.get("question", ""),
                "answer_text": ans,
                "followup_question": t.get("followup_question", ""),
                "followup_answer": t.get("followup_answer", ""),
                "tags": tags[:3],
                "what_worked": fb.get("what_worked") or "Addressed the prompt directly.",
                "what_was_missing": fb.get("to_sharpen") or "Include one specific outcome or number.",
                "stronger_rewrite": (
                    f"Start directly with the outcome, explain the key decision you made, and close with the measurable result."
                    if ans
                    else ""
                ),
            }
        )

    strengths: list[str] = []
    priorities: list[str] = []
    if video_review:
        strengths.extend(video_review.get("strengths") or [])
        for imp in video_review.get("improvements") or []:
            priorities.append(f"{imp['title']}: {imp['next_move']}")

    sc = (audio_summary or {}).get("session_score") or {}
    if sc.get("pace_score_0_100", 0) >= 80:
        strengths.append("Controlled speaking pace that gave the listener room to follow.")
    if sc.get("fluency_score_0_100", 100) < 75:
        priorities.append("Replace filler words and mid-sentence pauses with a short silent breath before starting a point.")

    overall = (
        (video_review or {}).get("overall_impression")
        or "You stayed engaged throughout the session. Lead with your main takeaway first and back it up with one concrete outcome on every answer."
    )
    return {
        "overall_impression": overall,
        "strengths": strengths[:2] or ["Completed a full spoken practice session."],
        "priorities": priorities[:2] or ["Open each answer with the result first, then walk through the steps."],
        "per_question": per_q,
    }


def build_full_debrief(
    turns: list[dict[str, Any]],
    role: str = "",
    resume_text: str = "",
    audio_summary: dict[str, Any] | None = None,
    video_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a cohesive Hiring-Manager Post-Review with per-question rewrites."""
    fallback = _fallback_debrief(turns, audio_summary, video_review)
    if not turns:
        return fallback

    compact_turns = []
    for t in turns[:6]:
        compact_turns.append(
            {
                "question": t.get("question", ""),
                "answer": (t.get("answer_text") or "")[:900],
                "followup_question": t.get("followup_question", ""),
                "followup_answer": (t.get("followup_answer") or "")[:600],
                "delivery": t.get("delivery") or {},
            }
        )

    sc = (audio_summary or {}).get("session_score") or {}
    v_stats = (video_review or {}).get("stats") or {}

    prompt = (
        "You are a senior hiring manager writing a clear, practical post-interview debrief.\n"
        f"Role/topic: {role or 'General interview'}\n"
        f"Resume notes: {resume_text[:600] if resume_text else 'None'}\n"
        f"Audio scores (0-100): {json.dumps({k: round(sc[k]) for k in ('overall_score_0_100', 'fluency_score_0_100', 'pace_score_0_100', 'steadiness_score_0_100', 'clarity_score_0_100') if k in sc})}\n"
        f"Camera presence: {json.dumps({k: v_stats[k] for k in ('eye_contact_pct', 'composed_pct') if v_stats.get(k) is not None})}\n"
        f"Q&A turns:\n{json.dumps(compact_turns)}\n\n"
        "For each Q&A turn, write honest feedback on BOTH content (relevance, structure, concrete proof) and delivery, "
        "plus a 'stronger_rewrite' showing how the candidate's OWN real story would sound sharpened to a senior standard "
        "(never invent fake companies/metrics; if an answer was empty, set stronger_rewrite to ''). "
        "Silently interpret obvious speech-to-text phonetic slips from the role/resume context rather than repeating or penalizing them.\n"
        "Return JSON with exact keys:\n"
        '{"overall_impression": "2-3 concise sentences", '
        '"strengths": ["up to 2 concise highlights"], '
        '"priorities": ["up to 2 actionable next-interview adjustments"], '
        '"per_question": [{"tags": ["2-3 short tags"], "what_worked": "1-2 sentences", '
        '"what_was_missing": "1-2 sentences", "stronger_rewrite": "concise 3-4 sentence example rewrite"}]}'
    )

    parsed = _call_gemini_json(prompt, tier="review", timeout_s=22.0, max_output_tokens=1400)
    if isinstance(parsed, dict) and parsed.get("overall_impression"):
        pq_raw = parsed.get("per_question")
        merged_pq: list[dict[str, Any]] = []
        for idx, base_item in enumerate(fallback["per_question"]):
            ai_item = pq_raw[idx] if isinstance(pq_raw, list) and idx < len(pq_raw) and isinstance(pq_raw[idx], dict) else {}
            merged_pq.append(
                {
                    **base_item,
                    "tags": [str(x).strip() for x in (ai_item.get("tags") or base_item["tags"])[:3] if str(x).strip()],
                    "what_worked": str(ai_item.get("what_worked") or base_item["what_worked"]).strip(),
                    "what_was_missing": str(ai_item.get("what_was_missing") or base_item["what_was_missing"]).strip(),
                    "stronger_rewrite": str(
                        ai_item["stronger_rewrite"]
                        if ai_item.get("stronger_rewrite") is not None
                        else base_item["stronger_rewrite"]
                    ).strip(),
                }
            )
        return {
            "overall_impression": str(parsed["overall_impression"]).strip(),
            "strengths": [str(s).strip() for s in (parsed.get("strengths") or fallback["strengths"])[:2] if str(s).strip()],
            "priorities": [str(p).strip() for p in (parsed.get("priorities") or fallback["priorities"])[:2] if str(p).strip()],
            "per_question": merged_pq,
        }

    return fallback
