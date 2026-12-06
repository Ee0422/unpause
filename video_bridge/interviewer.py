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


DISCOURSE_FILLERS = {"like", "basically", "actually", "literally", "you know", "i mean", "sort of", "kind of", "so"}


def _issue(quote: str, problem: str, fix: str) -> dict[str, str]:
    return {"quote": quote.strip(), "problem": problem.strip(), "fix": fix.strip()}


def _filler_issue(delivery: dict[str, Any], min_count: int = 3) -> dict[str, str] | None:
    breakdown = delivery.get("filler_breakdown") or {}
    total = int(delivery.get("fillers_count") or 0)
    if total < min_count or not breakdown:
        return None
    ranked = sorted(breakdown.items(), key=lambda kv: -int(kv[1]))
    word, n = ranked[0]
    problem = f"You said “{word}” {n} time{'s' if int(n) != 1 else ''}"
    if len(ranked) > 1 and int(ranked[1][1]) >= 2:
        problem += f", and “{ranked[1][0]}” {ranked[1][1]} times"
    problem += "."
    if word in DISCOURSE_FILLERS:
        fix = f"Cut “{word}”. Every sentence above works without it, so just drop it."
    else:
        fix = (
            f"Don't say “{word}”. When you need a second to think, close your mouth and stay silent. "
            "A one-second pause sounds confident; a filler sounds unsure."
        )
    return _issue(str(delivery.get("filler_example") or ""), problem, fix)


def _pause_issue(delivery: dict[str, Any], min_ms: int = 2500) -> dict[str, str] | None:
    pause_ms = int(delivery.get("longest_pause_ms") or 0)
    if pause_ms < min_ms:
        return None
    secs = round(pause_ms / 1000.0, 1)
    before = str(delivery.get("pause_before") or "").strip()
    after = str(delivery.get("pause_after") or "").strip()
    quote = f"…{before} [{secs}s silence] {after}…" if (before or after) else ""
    return _issue(
        quote,
        f"You went silent for {secs} seconds mid-answer and lost your thread.",
        "Before you start, decide three beats: the situation, what you did, the result. "
        "If you get lost, say the next beat out loud (“So what I did was…”) instead of searching in silence.",
    )


def _delivery_issue(delivery: dict[str, Any], word_count: int) -> dict[str, str] | None:
    """The single most important delivery problem, with the exact moment it happened."""
    wpm = delivery.get("wpm")
    eye = delivery.get("eye_contact_pct")
    fillers = int(delivery.get("fillers_count") or 0)
    per_100 = (fillers / max(1, word_count)) * 100

    if fillers >= 5 or (fillers >= 3 and per_100 >= 6):
        return _filler_issue(delivery)
    pause = _pause_issue(delivery, 3000)
    if pause:
        return pause
    if wpm and wpm > 180:
        return _issue(
            "",
            f"You spoke at about {round(wpm)} words per minute. That is too fast to follow; aim for 130–160.",
            "Stop completely at every full stop. After you say a number or a result, wait one beat before the next sentence.",
        )
    if wpm and wpm < 100 and word_count >= 20:
        return _issue(
            "",
            f"You spoke at about {round(wpm)} words per minute, which drags; aim for 130–160.",
            "Know your next sentence before you start it, and say it in one go instead of word by word.",
        )
    filler = _filler_issue(delivery)
    if filler:
        return filler
    pause = _pause_issue(delivery)
    if pause:
        return pause
    if eye is not None and eye < 60:
        return _issue(
            "",
            f"You looked at the camera only {eye}% of the time.",
            "Look at the lens, not at your own video, whenever you state a result. "
            "Try “Hide me” so there is nothing else on screen to look at.",
        )
    return None


def _last_words(text: str, n: int = 12) -> str:
    words = (text or "").split()
    if not words:
        return ""
    return ("…" if len(words) > n else "") + " ".join(words[-n:])


def _fallback_evaluate_fast(
    question: str,
    answer_text: str,
    delivery: dict[str, Any],
    is_followup: bool,
) -> dict[str, Any]:
    words = re.findall(r"[a-zA-Z0-9']+", answer_text or "")
    wc = len(words)
    has_numbers = bool(re.search(r"\b\d+(?:%|\s*(?:ms|s|x|k|m|days|weeks|users|people))?", answer_text or "", re.I))

    if wc == 0:
        return {
            "no_speech": True,
            "headline": "We didn't hear your answer",
            "issues": [
                _issue(
                    "",
                    "No speech was picked up from your microphone.",
                    "Check the microphone in Settings (and that the browser is allowed to use it), then try again.",
                )
            ],
            "what_worked": "",
            "to_sharpen": "Check your microphone permission or input in Settings, then try again.",
            "followup_question": "",
            "spoken_response": "I didn't quite catch you there — check your microphone and give that answer another try.",
        }

    if wc < 8:
        followup = "" if is_followup else "Could you walk through a concrete example with the result?"
        issue = _issue(
            answer_text.strip(),
            f"That was only {wc} words, which isn't enough to show what you did.",
            "Answer in three sentences: the situation, what you personally did, and what changed because of it.",
        )
        spoken = f"That was a bit brief. {issue['fix']}"
        if followup:
            spoken = f"{spoken} {followup}"
        return {
            "no_speech": False,
            "headline": "Too short to show what you did",
            "issues": [issue],
            "what_worked": "",
            "to_sharpen": issue["fix"],
            "followup_question": followup,
            "spoken_response": spoken,
        }

    issues: list[dict[str, str]] = []
    if not has_numbers:
        issues.append(
            _issue(
                _last_words(answer_text),
                "You ended without saying what changed, so the interviewer can't tell if it worked.",
                "Finish with one sentence that starts “The result was…” and give a number or a concrete change "
                "(for example: “The result was the weekly report went from two days to three hours.”).",
            )
        )
    d_issue = _delivery_issue(delivery, wc)
    if d_issue:
        issues.append(d_issue)

    if not issues:
        headline = "Clear answer — tighten the opening"
        issues.append(
            _issue(
                " ".join(answer_text.split()[:12]) + ("…" if wc > 12 else ""),
                "The first sentence is setup, so your result arrives late.",
                "Open with the outcome in one sentence, then explain how you got there.",
            )
        )
    elif not has_numbers:
        headline = "Add the result you achieved"
    else:
        headline = "Good substance — fix the delivery"

    followup = ""
    if not is_followup:
        followup = (
            "What specifically changed or improved as a result of what you did?"
            if not has_numbers
            else "What was the toughest trade-off in that situation, and why did you choose that path?"
        )

    spoken = f"{issues[0]['problem']} {issues[0]['fix']}"
    if followup:
        spoken = f"{spoken} Here is a follow-up: {followup}"

    return {
        "no_speech": False,
        "headline": headline,
        "issues": issues[:3],
        "what_worked": "",
        "to_sharpen": issues[0]["fix"],
        "followup_question": followup,
        "spoken_response": spoken,
    }


def _clean_issues(raw: Any, answer_text: str, limit: int = 2) -> list[dict[str, str]]:
    """Keep model issues that are well-formed; drop quotes the candidate never actually said."""
    out: list[dict[str, str]] = []
    if not isinstance(raw, list):
        return out
    norm_answer = re.sub(r"[^a-z0-9 ]", "", (answer_text or "").lower())
    for item in raw:
        if not isinstance(item, dict):
            continue
        problem = str(item.get("problem") or "").strip()
        fix = str(item.get("fix") or "").strip()
        if not problem or not fix:
            continue
        quote = str(item.get("quote") or "").strip().strip("\"“”")
        norm_quote = re.sub(r"[^a-z0-9 ]", "", quote.lower()).strip()
        if norm_quote and norm_quote not in norm_answer:
            quote = ""
        out.append(_issue(quote, problem, fix))
        if len(out) >= limit:
            break
    return out


ISSUE_RULES = (
    "Each issue must be anchored in what the candidate actually said:\n"
    '- "quote": copy 4-14 words VERBATIM from their answer where the problem happens (or "" if the problem is something missing entirely).\n'
    '- "problem": what is wrong there, in plain words, max 20 words. Never vague labels like "lacked clarity" or "disjointed" on their own; say what exactly is missing or wrong.\n'
    '- "fix": exactly what to say or do instead, max 35 words. Include an example sentence built from THEIR story in quotes '
    '(e.g. Say: "I rewrote the import step, which cut load time from 8 to 2 seconds."). Never invent companies or numbers they did not mention; use [your number] as a placeholder.\n'
    "No praise. No generic advice like \"be more specific\" unless you show the specific sentence.\n"
)


def evaluate_answer_fast(
    question: str,
    answer_text: str,
    delivery: dict[str, Any] | None = None,
    role: str = "",
    is_followup: bool = False,
) -> dict[str, Any]:
    """Return instant, quote-anchored feedback (content from the model, delivery from measurements) + 1 follow-up."""
    deliv = delivery or {}
    text = (answer_text or "").strip()
    words = re.findall(r"[a-zA-Z0-9']+", text)
    fallback = _fallback_evaluate_fast(question, text, deliv, is_followup=is_followup)
    if len(words) < 6:
        return fallback

    followup_rule = (
        'Set "followup_question" to "". '
        'For "spoken_response", write 1-2 direct spoken sentences naming the #1 content fix and how to do it.'
        if is_followup
        else 'Set "followup_question" to 1 sharp, natural follow-up question probing a specific claim, gap, or missing outcome in their exact answer (under 22 words). '
        'For "spoken_response", write 2 natural spoken sentences as a real interviewer: name the #1 fix concretely '
        '(what they said, what to say instead), then lead into the follow-up (under 50 words, plain prose only).'
    )

    prompt = (
        "You are a direct 1-on-1 interview coach giving feedback right after a candidate finishes one answer.\n"
        f"Role: {role or 'General interview'}\n"
        f"Question asked: {question}\n"
        f"Candidate spoken answer (live transcript, fillers included): {text[:1400]}\n\n"
        "Find the 1-2 most important CONTENT problems (not answering the question, no clear result, vague claim, "
        "no personal role, rambling order). Delivery (fillers, pace, pauses) is measured separately; do not list it.\n"
        + ISSUE_RULES
        + "The transcript comes from live speech recognition; silently interpret obvious phonetic slips "
        "(for example, 'age bridge' in hardware means 'H-bridge') and never quote or penalize them.\n"
        f"{followup_rule}\n"
        "Return JSON with exact keys:\n"
        '{"headline": "4-7 word verdict naming the main problem", '
        '"issues": [{"quote": "...", "problem": "...", "fix": "..."}], '
        '"followup_question": "...", "spoken_response": "..."}'
    )
    parsed = _call_gemini_json(prompt, tier="fast", timeout_s=9.0, max_output_tokens=520)
    content_issues = _clean_issues(parsed.get("issues") if isinstance(parsed, dict) else None, text)
    if not content_issues:
        return fallback

    issues = content_issues[:2]
    d_issue = _delivery_issue(deliv, len(words))
    if d_issue:
        issues.append(d_issue)

    followup_out = (
        "" if is_followup else str(parsed.get("followup_question") or fallback["followup_question"]).strip()
    )
    spoken_out = str(parsed.get("spoken_response") or "").strip()
    if not spoken_out:
        spoken_out = f"{issues[0]['problem']} {issues[0]['fix']}"
        if followup_out:
            spoken_out = f"{spoken_out} {followup_out}"
    return {
        "no_speech": False,
        "headline": str(parsed.get("headline") or fallback["headline"]).strip(),
        "issues": issues,
        "what_worked": "",
        "to_sharpen": issues[0]["fix"],
        "followup_question": followup_out,
        "spoken_response": spoken_out,
    }


def _session_filler_priority(turns: list[dict[str, Any]]) -> tuple[str, str] | None:
    """(filler word, priority sentence) for the session's most-used filler, if it was a real habit."""
    totals: dict[str, int] = {}
    example = ""
    for t in turns:
        deliv = t.get("delivery") or {}
        for w, n in (deliv.get("filler_breakdown") or {}).items():
            totals[w] = totals.get(w, 0) + int(n)
        if not example and deliv.get("filler_example"):
            example = str(deliv["filler_example"])
    if not totals:
        return None
    word, n = max(totals.items(), key=lambda kv: kv[1])
    if n < 4:
        return None
    where = f" (e.g. “{example}”)" if example else ""
    if word in DISCOURSE_FILLERS:
        return word, f"Cut “{word}”: you said it {n} times{where}. The sentences work without it."
    return word, f"Stop saying “{word}”: you said it {n} times{where}. When you need time, stay silent for a second instead."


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
        issues = list(fb.get("issues") or [])
        fu_fb = t.get("followup_feedback") or {}
        for extra in fu_fb.get("issues") or []:
            if len(issues) >= 4:
                break
            issues.append(extra)
        per_q.append(
            {
                "question": t.get("question", ""),
                "answer_text": ans,
                "followup_question": t.get("followup_question", ""),
                "followup_answer": t.get("followup_answer", ""),
                "tags": tags[:3],
                "issues": issues,
                "what_worked": fb.get("what_worked") or "",
                "what_was_missing": fb.get("to_sharpen") or "Include one specific outcome or number.",
                "stronger_rewrite": (
                    "Start directly with the outcome, explain the key decision you made, and close with the measurable result."
                    if ans
                    else ""
                ),
            }
        )

    strengths: list[str] = []
    priorities: list[str] = []
    filler_p = _session_filler_priority(turns)
    if filler_p:
        priorities.append(filler_p[1])
    if video_review:
        strengths.extend(video_review.get("strengths") or [])
        for imp in video_review.get("improvements") or []:
            priorities.append(f"{imp['title']}: {imp['next_move']}")

    sc = (audio_summary or {}).get("session_score") or {}
    if sc.get("pace_score_0_100", 0) >= 80:
        strengths.append("Controlled speaking pace that gave the listener room to follow.")

    overall = (
        (video_review or {}).get("overall_impression")
        or "Lead every answer with your result in one sentence, then back it up with what you personally did."
    )
    return {
        "overall_impression": overall,
        "strengths": strengths[:2] or ["Completed a full spoken practice session."],
        "priorities": priorities[:3]
        or ["Open each answer with the result in one sentence (“I cut X from A to B”), then explain how."],
        "per_question": per_q,
    }


def build_full_debrief(
    turns: list[dict[str, Any]],
    role: str = "",
    resume_text: str = "",
    audio_summary: dict[str, Any] | None = None,
    video_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Post-interview debrief: quote-anchored problems per question, concrete priorities, and rewrites."""
    fallback = _fallback_debrief(turns, audio_summary, video_review)
    if not turns:
        return fallback

    compact_turns = []
    for t in turns[:6]:
        deliv = t.get("delivery") or {}
        compact_turns.append(
            {
                "question": t.get("question", ""),
                "answer": (t.get("answer_text") or "")[:900],
                "followup_question": t.get("followup_question", ""),
                "followup_answer": (t.get("followup_answer") or "")[:600],
                "delivery": {
                    k: deliv[k]
                    for k in ("wpm", "fillers_count", "filler_breakdown", "filler_example", "longest_pause_ms", "eye_contact_pct")
                    if deliv.get(k) not in (None, "", {})
                },
            }
        )

    sc = (audio_summary or {}).get("session_score") or {}
    v_stats = (video_review or {}).get("stats") or {}
    filler_p = _session_filler_priority(turns)

    prompt = (
        "You are a senior hiring manager writing a direct post-interview debrief whose only job is to help the "
        "candidate fix their mistakes next time.\n"
        f"Role/topic: {role or 'General interview'}\n"
        f"Resume notes: {resume_text[:600] if resume_text else 'None'}\n"
        f"Audio scores (0-100): {json.dumps({k: round(sc[k]) for k in ('overall_score_0_100', 'fluency_score_0_100', 'pace_score_0_100', 'steadiness_score_0_100', 'clarity_score_0_100') if k in sc})}\n"
        f"Camera presence: {json.dumps({k: v_stats[k] for k in ('eye_contact_pct', 'composed_pct') if v_stats.get(k) is not None})}\n"
        f"Q&A turns:\n{json.dumps(compact_turns)}\n\n"
        "For each Q&A turn give up to 3 issues (content AND delivery) following these rules:\n"
        + ISSUE_RULES
        + "For each turn also write 'stronger_rewrite': how THEIR OWN story would sound fixed, 3-4 sentences, result first "
        "(never invent companies or metrics; use [your number] where a number belongs; '' if the answer was empty).\n"
        "'priorities': up to 3 habits to change next interview, most important first. Each one sentence pattern: "
        "the habit, one real quoted moment from their answers where it happened, and the exact replacement. "
        'Example: Lead with the result: in Q2 you opened with "so basically we had this project where" — open with '
        '"I cut onboarding from two weeks to [your number] days by…" instead.\n'
        "Silently interpret obvious speech-to-text slips rather than quoting or penalizing them.\n"
        "Return JSON with exact keys:\n"
        '{"overall_impression": "2 sentences: the biggest pattern and its fix", '
        '"strengths": ["up to 2 short highlights"], '
        '"priorities": ["..."], '
        '"per_question": [{"tags": ["2-3 short tags"], "issues": [{"quote": "...", "problem": "...", "fix": "..."}], '
        '"what_was_missing": "1 sentence", "stronger_rewrite": "..."}]}'
    )

    parsed = _call_gemini_json(prompt, tier="review", timeout_s=24.0, max_output_tokens=2200)
    if isinstance(parsed, dict) and parsed.get("overall_impression"):
        pq_raw = parsed.get("per_question")
        merged_pq: list[dict[str, Any]] = []
        for idx, base_item in enumerate(fallback["per_question"]):
            ai_item = pq_raw[idx] if isinstance(pq_raw, list) and idx < len(pq_raw) and isinstance(pq_raw[idx], dict) else {}
            full_answer = f"{base_item['answer_text']} {base_item.get('followup_answer') or ''}"
            ai_issues = _clean_issues(ai_item.get("issues"), full_answer, limit=3)
            merged_pq.append(
                {
                    **base_item,
                    "tags": [str(x).strip() for x in (ai_item.get("tags") or base_item["tags"])[:3] if str(x).strip()],
                    "issues": ai_issues or base_item["issues"],
                    "what_was_missing": str(ai_item.get("what_was_missing") or base_item["what_was_missing"]).strip(),
                    "stronger_rewrite": str(
                        ai_item["stronger_rewrite"]
                        if ai_item.get("stronger_rewrite") is not None
                        else base_item["stronger_rewrite"]
                    ).strip(),
                }
            )
        priorities = [str(p).strip() for p in (parsed.get("priorities") or [])[:3] if str(p).strip()]
        # Measured filler habit always leads, unless the model already named that exact word.
        if filler_p and not any(re.search(rf"{re.escape(filler_p[0])}", p, re.I) for p in priorities):
            priorities = [filler_p[1]] + priorities
        return {
            "overall_impression": str(parsed["overall_impression"]).strip(),
            "strengths": [str(s).strip() for s in (parsed.get("strengths") or fallback["strengths"])[:2] if str(s).strip()],
            "priorities": priorities[:3] or fallback["priorities"],
            "per_question": merged_pq,
        }

    return fallback
