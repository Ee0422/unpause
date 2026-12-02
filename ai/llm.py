"""Root-cause diagnosis and follow-up verification (LLM with safe offline fallback)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from ai.fusion import count_hedging_hits


def _load_env() -> None:
    """Load .env lazily if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _extract_topic_hint(trigger_text: str) -> str:
    """Pull a concise topic phrase from the trigger snippet for grounded feedback."""
    stop_words = {
        "the",
        "and",
        "that",
        "this",
        "with",
        "from",
        "have",
        "were",
        "they",
        "used",
        "when",
        "what",
        "then",
        "just",
        "like",
        "kind",
        "sort",
        "know",
        "mean",
        "think",
        "about",
        "there",
        "their",
        "because",
        "basically",
        "actually",
        "really",
    }
    words = [
        w
        for w in re.findall(r"[a-zA-Z0-9_-]{3,}", trigger_text.lower())
        if w not in stop_words
    ]
    if not words:
        return "that point"
    return " ".join(words[:3])


def fallback_diagnose(cluster: dict[str, Any], scenario: str = "general_interview") -> dict[str, Any]:
    """Deterministic root-cause classifier used offline or if LLM calls fail."""
    raw_types = set(cluster.get("raw_types", []))
    trigger_text = cluster.get("trigger_text", "")
    topic = _extract_topic_hint(trigger_text)

    has_pause = "long_pause" in raw_types
    has_volume = "volume_drop" in raw_types or "rms_drop" in raw_types
    has_speed = "speed_up" in raw_types
    has_filler = "filler_word" in raw_types
    has_video_stress = bool(raw_types & {"look_away", "stress", "frown", "gaze_shift"})

    if has_speed and (has_filler or has_volume or has_video_stress):
        root_cause = "rushing_weak_point"
        diagnosis = "Rushing past an under-explained point"
        nudge = f"Slow down around '{topic}' and give one concrete detail before moving on."
        follow_up = f"What specific trade-off or step made '{topic}' work in practice?"
        confidence = 0.82
    elif has_pause and (has_volume or has_video_stress) and len(raw_types) >= 2:
        if "not sure" in trigger_text.lower() or "maybe" in trigger_text.lower():
            root_cause = "knowledge_gap"
            diagnosis = "Possible knowledge gap or missing detail"
            nudge = f"State what you know clearly for '{topic}', then name the exact edge case."
            follow_up = f"Can you walk through how '{topic}' handles failures or edge cases?"
            confidence = 0.85
        else:
            root_cause = "story_transition_gap"
            diagnosis = "Transition gap (not a knowledge gap)"
            nudge = f"Say the outcome of '{topic}' first, then explain how it connects."
            follow_up = f"Which part of '{topic}' was hardest to get right?"
            confidence = 0.84
    elif has_volume or has_video_stress:
        root_cause = "low_confidence_nerves"
        diagnosis = "Delivery nerves rather than weak substance"
        nudge = "Keep your volume steady through the final words of your sentence."
        follow_up = f"In one crisp sentence, why did your approach to '{topic}' matter?"
        confidence = 0.75
    else:
        root_cause = "story_transition_gap"
        diagnosis = "Brief phrasing stall while organizing the next point"
        nudge = "Pause cleanly for half a beat, then open with the main takeaway."
        follow_up = f"What is the key result you want the listener to remember about '{topic}'?"
        confidence = 0.68

    should_interrupt = len(raw_types) >= 2 or confidence >= 0.72

    return {
        "t_ms": cluster.get("t_ms", 0),
        "trigger_text": trigger_text,
        "detected_signals": cluster.get("detected_signals", []),
        "sources": cluster.get("sources", []),
        "scenario": scenario,
        "root_cause": root_cause,
        "diagnosis": diagnosis,
        "should_interrupt_now": bool(should_interrupt),
        "confidence": round(confidence, 2),
        "verified_cleared": False,
        "feedback": {
            "nudge": nudge,
            "follow_up_question": follow_up,
        },
        "analysis_backend": "local_heuristic",
    }


def _strip_json_fences(text: str) -> str:
    """Remove optional markdown code fences around JSON text."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _call_gemini(prompt: str, api_key: str, model: str) -> dict[str, Any]:
    """Call Gemini via google-genai SDK and parse JSON output."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    return json.loads(_strip_json_fences(response.text or "{}"))


def _call_openai_compatible(prompt: str, api_key: str, model: str, base_url: str) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions endpoint using urllib."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are a concise real-time speaking coach. Respond with JSON only."},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    content = payload["choices"][0]["message"]["content"]
    return json.loads(_strip_json_fences(content))


def _invoke_llm_json(prompt: str) -> dict[str, Any] | None:
    """Try configured LLM provider; return None if unconfigured or on failure."""
    _load_env()
    api_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    if not api_key.strip():
        return None

    default_model = "gemini-2.5-flash" if os.getenv("GEMINI_API_KEY") and not os.getenv("LLM_API_KEY") else "gpt-4o-mini"
    model = (os.getenv("LLM_MODEL") or default_model).strip()
    base_url = (os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1").strip()

    try:
        if model.lower().startswith("gemini"):
            return _call_gemini(prompt, api_key=api_key, model=model)
        return _call_openai_compatible(prompt, api_key=api_key, model=model, base_url=base_url)
    except (ImportError, urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError, Exception):
        return None


def diagnose_cluster(
    cluster: dict[str, Any],
    scenario: str = "general_interview",
    context_text: str = "",
    offline: bool = False,
) -> dict[str, Any]:
    """Diagnose the root cause of a fused anomaly cluster and produce coaching feedback."""
    baseline = fallback_diagnose(cluster, scenario=scenario)
    if offline:
        return baseline

    prompt = (
        "Analyze this short speaking stumble during a high-pressure Q&A.\n"
        f"Scenario: {scenario}\n"
        f"Optional context: {context_text[:500] if context_text else 'None'}\n"
        f"Detected signals: {json.dumps(cluster.get('detected_signals', []))}\n"
        f"Trigger snippet: {cluster.get('trigger_text', '')}\n"
        f"Surrounding transcript: {cluster.get('surrounding_text', '')}\n\n"
        "Return a JSON object with keys:\n"
        '- "root_cause": one of ["knowledge_gap", "story_transition_gap", "low_confidence_nerves", "rushing_weak_point"]\n'
        '- "diagnosis": concise 1-sentence explanation\n'
        '- "should_interrupt_now": boolean\n'
        '- "confidence": number between 0.0 and 1.0\n'
        '- "nudge": 1 actionable sentence telling the speaker how to reframe\n'
        '- "follow_up_question": 1 targeted verification question anchored to their exact topic\n'
    )

    llm_data = _invoke_llm_json(prompt)
    if not isinstance(llm_data, dict):
        return baseline

    allowed_causes = {
        "knowledge_gap",
        "story_transition_gap",
        "low_confidence_nerves",
        "rushing_weak_point",
    }
    root_cause = str(llm_data.get("root_cause", baseline["root_cause"]))
    if root_cause not in allowed_causes:
        root_cause = baseline["root_cause"]

    nudge = str(llm_data.get("nudge") or baseline["feedback"]["nudge"]).strip()
    follow_up = str(llm_data.get("follow_up_question") or baseline["feedback"]["follow_up_question"]).strip()
    diagnosis = str(llm_data.get("diagnosis") or baseline["diagnosis"]).strip()

    try:
        confidence = max(0.0, min(1.0, float(llm_data.get("confidence", baseline["confidence"]))))
    except (TypeError, ValueError):
        confidence = baseline["confidence"]

    should_interrupt = bool(llm_data.get("should_interrupt_now", baseline["should_interrupt_now"]))

    merged = dict(baseline)
    merged.update(
        {
            "root_cause": root_cause,
            "diagnosis": diagnosis,
            "should_interrupt_now": should_interrupt,
            "confidence": round(confidence, 2),
            "feedback": {
                "nudge": nudge,
                "follow_up_question": follow_up,
            },
            "analysis_backend": "llm",
        }
    )
    return merged


def verify_followup_answer(
    diagnosis_item: dict[str, Any],
    user_reply: str,
    offline: bool = False,
) -> dict[str, Any]:
    """Verify whether the user's follow-up answer resolves the flagged knowledge/clarity concern."""
    updated = dict(diagnosis_item)
    reply = user_reply.strip()
    follow_up_q = diagnosis_item.get("feedback", {}).get("follow_up_question", "")

    if not offline and reply:
        prompt = (
            "Evaluate whether the candidate's follow-up answer demonstrates real understanding.\n"
            f"Original trigger text: {diagnosis_item.get('trigger_text', '')}\n"
            f"Follow-up question: {follow_up_q}\n"
            f"Candidate answer: {reply}\n\n"
            "Return JSON with keys:\n"
            '- "verified_cleared": boolean (true if substantive and clear)\n'
            '- "verification_note": short 1-sentence verdict\n'
        )
        llm_data = _invoke_llm_json(prompt)
        if isinstance(llm_data, dict) and "verified_cleared" in llm_data:
            cleared = bool(llm_data["verified_cleared"])
            note = str(
                llm_data.get("verification_note")
                or ("Nervous, but you know it — flag cleared." if cleared else "Still needs a more concrete explanation.")
            ).strip()
            updated["verified_cleared"] = cleared
            updated["verification_note"] = note
            return updated

    # Offline / fallback evaluation heuristic
    words = re.findall(r"[a-zA-Z0-9_-]+", reply.lower())
    hedges = count_hedging_hits(reply)
    uncertainty_markers = ("don't know", "not sure", "forgot", "no idea", "maybe", "guess")
    uncertain = any(m in reply.lower() for m in uncertainty_markers)

    cleared = len(words) >= 8 and not uncertain and hedges <= 1
    if cleared:
        note = "Nervous, but you know it — flag cleared."
    else:
        note = "Still vague or uncertain — try giving one concrete mechanism or outcome."

    updated["verified_cleared"] = cleared
    updated["verification_note"] = note
    return updated
