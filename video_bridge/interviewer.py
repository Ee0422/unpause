"""Cost-minimized 1-on-1 interviewer, fast turn evaluator, and hiring-manager debrief.

Queries Gemini's live /v1beta/models endpoint once per API key to ensure only
currently available, non-deprecated Flash / Flash-Lite models are used, and
falls back cleanly to local heuristics when no key is configured.
"""

from __future__ import annotations

import io
import json
import logging
import os
import random
import re
import threading
import time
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

ILMU_DEFAULT_BASE_URL = "https://api.ilmu.ai/v1"
PREFERRED_ILMU_FAST_MODELS = ("ilmu-glm-5.3-flash", "ilmu-mini-v3.3")
PREFERRED_ILMU_REVIEW_MODELS = ("ilmu-glm-5.3-flash", "ilmu-mini-v3.3")

FREE_PRACTICE_MAX_FOLLOWUPS = 6
ADAPTIVE_MAX_FOLLOWUPS = 1
FREE_PRACTICE_MAX_CONSECUTIVE_DEPTH = 2

_CACHE_LOCK = threading.Lock()
_DISCOVERED_MODELS: dict[str, list[str]] = {}
_ILMU_COOLDOWN_UNTIL = 0.0
logger = logging.getLogger("unpause.llm")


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


def _get_ilmu_api_key() -> str:
    _load_env()
    return (os.getenv("ILMU_API_KEY") or "").strip()


def _get_ilmu_base_url() -> str:
    _load_env()
    return (os.getenv("ILMU_BASE_URL") or ILMU_DEFAULT_BASE_URL).strip().rstrip("/")


def is_ilmu_configured() -> bool:
    return bool(_get_ilmu_api_key())


def is_gemini_key_configured() -> bool:
    return bool(_get_api_key())


def is_gemini_configured() -> bool:
    return bool(_get_ilmu_api_key() or _get_api_key())


def normalize_llm_provider(provider: str | None) -> str:
    cleaned = str(provider or "").strip().lower()
    if cleaned == "gemini":
        return "gemini"
    if cleaned == "ilmu":
        return "ilmu"
    return "ilmu" if is_ilmu_configured() else "gemini"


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


def _select_ilmu_models(tier: str = "fast") -> list[str]:
    _load_env()
    env_override = (
        os.getenv("ILMU_FAST_MODEL" if tier == "fast" else "ILMU_REVIEW_MODEL")
        or os.getenv("ILMU_MODEL")
        or ""
    ).strip()
    prefs = PREFERRED_ILMU_FAST_MODELS if tier == "fast" else PREFERRED_ILMU_REVIEW_MODELS
    candidates: list[str] = []
    if env_override:
        candidates.append(env_override)
    for m in prefs:
        if m not in candidates:
            candidates.append(m)
    return candidates


def _call_ilmu_json(
    prompt: str,
    *,
    tier: str = "fast",
    timeout_s: float = 8.0,
    max_output_tokens: int = 450,
    temperature: float = 0.25,
) -> dict[str, Any] | None:
    """Invoke YTL AI Labs ILMU (OpenAI-compatible) and parse strict JSON; None on failure."""
    global _ILMU_COOLDOWN_UNTIL
    api_key = _get_ilmu_api_key()
    if not api_key:
        return None
    with _CACHE_LOCK:
        if time.time() < _ILMU_COOLDOWN_UNTIL:
            return None

    base_url = _get_ilmu_base_url()
    url = f"{base_url}/chat/completions"
    effective_timeout = 11.0 if tier == "fast" else min(float(timeout_s), 22.0)
    ilmu_system = (
        "Return valid JSON only. "
        "When generating interview questions, write ONE single conversational sentence per question "
        "(12-18 words max — never split into two sentences or tack on a second question). "
        "When writing coaching feedback or debriefs, address the speaker directly in second person "
        "('You ...', never 'They' or 'The candidate'), and never write generic checklist bullets "
        "('You didn't explain X / You didn't describe Y') that just repeat the question — "
        "diagnose what they actually did (e.g., echoed the question, dismissed it, made an unrealistic claim, "
        "stayed vague, or gave an opinion instead of a real story)."
    )

    for model in _select_ilmu_models(tier)[:2]:
        body = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": ilmu_system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": float(temperature),
                "max_tokens": int(max_output_tokens),
                "response_format": {"type": "json_object"},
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
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            choices = payload.get("choices") or []
            if not choices:
                continue
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "").strip()
            if not text:
                continue
            parsed = json.loads(_strip_json_fences(text))
            if isinstance(parsed, dict):
                logger.info("llm ok provider=ilmu model=%s tier=%s", model, tier)
                return parsed
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 402, 403):
                with _CACHE_LOCK:
                    _ILMU_COOLDOWN_UNTIL = time.time() + 300.0
                logger.warning("llm fallback provider=ilmu status=%s cooldown=300s", exc.code)
                return None
            continue
        except Exception:
            continue

    return None


def _call_gemini_direct_json(
    prompt: str,
    *,
    tier: str = "fast",
    timeout_s: float = 9.0,
    max_output_tokens: int = 450,
    temperature: float = 0.25,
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
                "temperature": float(temperature),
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
                logger.info("llm ok provider=gemini model=%s tier=%s", model, tier)
                return parsed
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404) and idx == 0:
                # Refresh model list once if cached model changed.
                resolve_available_gemini_models(api_key, force_refresh=True)
            continue
        except Exception:
            continue

    return None


def _call_gemini_json(
    prompt: str,
    *,
    tier: str = "fast",
    timeout_s: float = 9.0,
    max_output_tokens: int = 450,
    temperature: float = 0.25,
    provider: str | None = None,
) -> dict[str, Any] | None:
    """Route structured JSON prompt to ILMU or Gemini with automatic cross-provider fallback."""
    chosen = normalize_llm_provider(provider)
    if chosen == "gemini":
        res = _call_gemini_direct_json(
            prompt,
            tier=tier,
            timeout_s=timeout_s,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )
        if res is not None:
            return res
        return _call_ilmu_json(
            prompt,
            tier=tier,
            timeout_s=timeout_s,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

    res = _call_ilmu_json(
        prompt,
        tier=tier,
        timeout_s=timeout_s,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )
    if res is not None:
        return res
    return _call_gemini_direct_json(
        prompt,
        tier=tier,
        timeout_s=timeout_s,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )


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


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


_INTERVIEW_ANGLES: dict[str, tuple[str, ...]] = {
    "mixed": (
        "debugging or diagnosing a real failure",
        "architecture or engineering trade-offs",
        "personal ownership and impact",
        "handling disagreement or stakeholder alignment",
        "shipping under tight deadlines or ambiguity",
        "improving performance, reliability, or cost",
        "learning quickly from a mistake or setback",
        "prioritizing competing tasks with limited resources",
    ),
    "technical": (
        "debugging an unexpected production or hardware failure",
        "weighing two technical approaches and choosing a trade-off",
        "designing for scale, latency, or reliability",
        "identifying a subtle bottleneck or edge case",
        "refactoring or simplifying a messy system safely",
        "testing, verification, and catching regressions",
        "dealing with technical debt vs. shipping fast",
        "explaining a complex technical decision clearly",
    ),
    "behavioral": (
        "resolving a conflict or disagreement on a team",
        "owning a mistake and what you changed afterward",
        "leading or stepping up without formal authority",
        "aligning stakeholders with competing priorities",
        "handling sudden scope changes or tight deadlines",
        "receiving tough feedback and acting on it",
        "making a hard call with incomplete information",
        "mentoring or unblocking a teammate under pressure",
    ),
}


def _default_questions(
    role: str,
    resume_text: str,
    count: int,
    *,
    focus: str = "mixed",
    avoid_questions: list[str] | None = None,
) -> list[str]:
    role_clean = (role or "").strip()
    lower = f"{role_clean} {resume_text}".lower()
    focus_clean = focus if focus in ("mixed", "technical", "behavioral") else "mixed"

    if any(k in lower for k in ("backend", "software", "engineer", "developer", "system", "api", "data", "hardware", "embedded", "firmware", "circuit")):
        tech_pool = [
            "Walk me through a technical project you built and the hardest trade-off you had to make.",
            "Tell me about a time a system or circuit failed during testing — how did you track down the root cause?",
            "What was the trickiest performance or reliability bottleneck you fixed, and how did you verify the improvement?",
            "Describe a technical design choice you would change if you rebuilt that project today.",
            "How did you test and validate that your implementation handled edge cases before shipping?",
            "Tell me about a time you had to simplify an overly complex design or codebase.",
        ]
        beh_pool = [
            "Describe a situation where you had to ship with incomplete requirements or tight deadlines.",
            "Tell me about a technical disagreement with a teammate — how did you resolve it?",
            "Tell me about a mistake you made on a project and what you changed in your process afterward.",
            "When everything felt urgent on a sprint, how did you decide what to tackle first?",
            "Tell me about a time you stepped up to unblock a teammate or take ownership of a messy issue.",
            "Why are you interested in this engineering role right now?",
        ]
    elif any(k in lower for k in ("product", "pm", "business", "strategy", "marketing", "analyst")):
        tech_pool = [
            "Walk me through a metric drop you investigated — how did you separate noise from the real cause?",
            "How do you decide what to prioritize when engineering bandwidth is half of what stakeholders want?",
            "Describe a feature or campaign where user feedback contradicted your original hypothesis.",
            "Tell me about a trade-off between shipping fast and protecting long-term quality or trust.",
            "How did you define success metrics before launching your most recent initiative?",
        ]
        beh_pool = [
            "Tell me about a product or business decision where you had to align conflicting stakeholders.",
            "Walk me through a launch or initiative that didn't hit its goal — what did you change afterward?",
            "Tell me about a time leadership pushed back on your proposal — how did you respond?",
            "Describe a tough call you made without having complete data.",
            "What makes this role the right next step for you?",
        ]
    elif any(k in lower for k in ("thesis", "research", "viva", "defense", "phd", "academic")):
        tech_pool = [
            "In two minutes, what is the core problem your work solves and why does it matter?",
            "What is the biggest limitation or assumption in your approach, and how would you address it?",
            "How does your result compare against the strongest baseline in your field?",
            "Which experimental control or ablation gave you the most confidence in your conclusion?",
            "If your main assumption failed in practice, how would your method break and how would you adapt it?",
        ]
        beh_pool = [
            "If you had six more months on this work, what would you test next and why?",
            "Tell me about a hypothesis that failed completely and how it reshaped your research direction.",
            "How did you handle conflicting feedback from advisors or reviewers?",
            "Explain the practical impact of your findings to someone outside your subfield.",
        ]
    else:
        tech_pool = [
            "Tell me about a project or responsibility you're proud of — what actually changed because of your work?",
            "Walk me through a complex problem you broke down step by step until it was solved.",
            "Tell me about a workflow or process you improved — what was the measurable result?",
            "Describe a hard decision where you had to weigh two imperfect options.",
            "Tell me about a time you spotted an issue early before it became a bigger problem.",
        ]
        beh_pool = [
            "Tell me about a time something didn't go as planned. How did you handle it?",
            "Describe a disagreement with a teammate or stakeholder and how you reached a resolution.",
            "Tell me about a piece of tough feedback you received and what you did differently afterward.",
            "Describe a time you had to prioritize under tight deadlines with limited help.",
            "Why this role, and what strength would you bring in the first ninety days?",
        ]

    if focus_clean == "technical":
        pool = tech_pool + beh_pool
    elif focus_clean == "behavioral":
        pool = beh_pool + tech_pool
    else:
        pool = []
        for idx in range(max(len(tech_pool), len(beh_pool))):
            if idx < len(tech_pool):
                pool.append(tech_pool[idx])
            if idx < len(beh_pool):
                pool.append(beh_pool[idx])

    avoid_keys = {_norm_key(q) for q in (avoid_questions or []) if _norm_key(q)}
    fresh = [q for q in pool if _norm_key(q) not in avoid_keys]
    seen_backfill = {_norm_key(q) for q in fresh}
    rest = [q for q in pool if _norm_key(q) not in seen_backfill]

    # Shuffle within the focus preference window so sessions stay varied yet relevant.
    if focus_clean in ("technical", "behavioral"):
        primary_len = len(tech_pool) if focus_clean == "technical" else len(beh_pool)
        fresh_primary = [q for q in fresh if q in (tech_pool if focus_clean == "technical" else beh_pool)]
        fresh_secondary = [q for q in fresh if q not in fresh_primary]
        random.shuffle(fresh_primary)
        random.shuffle(fresh_secondary)
        ordered = fresh_primary + fresh_secondary
        if len(ordered) < count:
            random.shuffle(rest)
            ordered.extend(rest)
        _ = primary_len
    else:
        random.shuffle(fresh)
        ordered = fresh
        if len(ordered) < count:
            random.shuffle(rest)
            ordered.extend(rest)

    return ordered[: max(1, min(count, len(ordered)))]


def generate_interview_plan(
    role: str = "",
    resume_text: str = "",
    count: int = 3,
    focus: str = "mixed",
    avoid_questions: list[str] | None = None,
    llm_provider: str | None = None,
) -> dict[str, Any]:
    """Generate tailored, non-repeating interview questions upfront (1 compact Gemini call)."""
    count = max(1, min(int(count), 5))
    role_clean = (role or "").strip() or "General interview"
    resume_clean = (resume_text or "").strip()[:1500]
    focus_clean = str(focus or "mixed").strip().lower()
    if focus_clean not in ("mixed", "technical", "behavioral"):
        focus_clean = "mixed"

    recent_avoid = [
        " ".join(str(q or "").split()).strip()
        for q in (avoid_questions or [])
        if str(q or "").strip()
    ][-9:]
    avoid_keys = {_norm_key(q) for q in recent_avoid if _norm_key(q)}

    angle_pool = list(_INTERVIEW_ANGLES[focus_clean])
    sampled_angles = random.sample(angle_pool, k=min(count, len(angle_pool)))
    fallback_qs = _default_questions(
        role_clean,
        resume_clean,
        count,
        focus=focus_clean,
        avoid_questions=recent_avoid,
    )

    avoid_block = ""
    if recent_avoid:
        avoid_lines = "\n".join(f"- {q}" for q in recent_avoid)
        avoid_block = (
            "\nDo NOT repeat or closely paraphrase any of these recently asked questions "
            "(choose fresh realistic scenarios instead):\n"
            f"{avoid_lines}\n"
        )

    focus_note = (
        "Focus on technical depth, debugging, system/design trade-offs, and hands-on execution."
        if focus_clean == "technical"
        else "Focus on behavioral scenarios: teamwork, conflict, ownership, prioritization, and learning from setbacks."
        if focus_clean == "behavioral"
        else "Mix practical technical/execution questions with behavioral ownership and teamwork scenarios."
    )

    prompt = (
        f"You are a sharp, fair hiring manager preparing a {count}-question 1-on-1 interview.\n"
        f"Role or topic: {role_clean}\n"
        f"Interview focus: {focus_clean} — {focus_note}\n"
        f"Candidate resume / job notes: {resume_clean if resume_clean else 'None provided'}\n"
        f"Cover these {len(sampled_angles)} distinct practical angles (one per question): "
        f"{'; '.join(sampled_angles)}.\n"
        f"{avoid_block}\n"
        f"Generate exactly {count} realistic, natural spoken interview questions tailored to this role "
        "(and specific projects/skills in the notes if provided).\n"
        "Question style rules:\n"
        "- Keep each question concise (under 24 words), direct, and easy to understand on the first listen.\n"
        "- Use clear, natural everyday spoken English — avoid stiff textbook wording or stacked buzzwords.\n"
        "- Keep real interview depth (trade-offs, debugging, hard choices, ownership, and measurable outcomes) — never trivial or overly simple.\n"
        "- Frame questions open to the candidate's own real projects or experience rather than quizzing one narrow concept or textbook comparison "
        "(only reference specific tech/terms if they appear in the role/notes or are standard for that role).\n"
        "- If the role is broad (e.g., electrical engineering, software engineering, business) and no notes specify a niche, keep questions open to any subfield rather than assuming one specialty (such as PCB layout or web microservices).\n"
        'Return JSON: {"questions": ["..."]}'
    )
    plan_kwargs: dict[str, Any] = {
        "tier": "fast",
        "timeout_s": 10.0,
        "max_output_tokens": 360,
        "temperature": 0.72,
    }
    if llm_provider is not None:
        plan_kwargs["provider"] = llm_provider
    parsed = _call_gemini_json(prompt, **plan_kwargs)
    if isinstance(parsed, dict) and isinstance(parsed.get("questions"), list):
        qs: list[str] = []
        seen_keys = set(avoid_keys)
        for q in parsed["questions"]:
            cleaned_q = " ".join(str(q or "").split()).strip()
            k = _norm_key(cleaned_q)
            if cleaned_q and k and k not in seen_keys:
                seen_keys.add(k)
                qs.append(cleaned_q)
        for fb in fallback_qs:
            if len(qs) >= count:
                break
            k = _norm_key(fb)
            if k and k not in seen_keys:
                seen_keys.add(k)
                qs.append(fb)
        if qs:
            return {"questions": qs[:count], "role_label": role_clean, "source": "adaptive"}

    return {"questions": fallback_qs, "role_label": role_clean, "source": "standard"}


DISCOURSE_FILLERS = {"like", "basically", "actually", "literally", "you know", "i mean", "sort of", "kind of", "so"}


def _clean_point_list(raw: Any, fallback_text: str = "", *, max_points: int = 3) -> list[str]:
    items: list[str] = []
    if isinstance(raw, list):
        candidates = raw
    elif isinstance(raw, str) and raw.strip():
        candidates = [raw]
    else:
        candidates = []

    for entry in candidates:
        cleaned = re.sub(r"^\s*[-•*]+\s*", "", str(entry or "")).strip()
        if cleaned:
            items.append(cleaned)
        if len(items) >= max_points:
            break

    if not items and fallback_text.strip():
        cleaned_fb = re.sub(r"^\s*[-•*]+\s*", "", fallback_text).strip()
        if cleaned_fb:
            items.append(cleaned_fb)
    return items


# Helpers below reuse _norm_key defined above.


def _issue(
    quote: str,
    problem: str = "",
    fix: str = "",
    *,
    problem_points: list[str] | None = None,
    solution_points: list[str] | None = None,
) -> dict[str, Any]:
    p_pts = _clean_point_list(problem_points, "", max_points=3)
    s_pts = _clean_point_list(solution_points, fix, max_points=3)
    headline = re.sub(r"^\s*[-•*]+\s*", "", problem or "").strip() or (p_pts[0] if p_pts else "")
    head_key = _norm_key(headline)
    deduped_pts = [pt for pt in p_pts if _norm_key(pt) != head_key]
    if not deduped_pts and headline:
        deduped_pts = [headline]
    return {
        "quote": quote.strip(),
        "problem": headline,
        "fix": fix.strip() or " ".join(s_pts),
        "problem_points": deduped_pts,
        "solution_points": s_pts,
    }


def _filler_issue(delivery: dict[str, Any], min_count: int = 3) -> dict[str, Any] | None:
    breakdown = delivery.get("filler_breakdown") or {}
    total = int(delivery.get("fillers_count") or 0)
    if total < min_count or not breakdown:
        return None
    ranked = sorted(breakdown.items(), key=lambda kv: -int(kv[1]))
    word, n = ranked[0]
    headline = f"You said “{word}” {n} time{'s' if int(n) != 1 else ''} in this answer."
    p_pts = []
    if len(ranked) > 1 and int(ranked[1][1]) >= 2:
        p_pts.append(f"You also repeated “{ranked[1][0]}” {ranked[1][1]} times.")
    if word in DISCOURSE_FILLERS:
        p_pts.append(f"Every sentence above still works if you remove “{word}”.")
        s_pts = [
            f"Say your sentence without “{word}” — drop it completely.",
            "Take a half-second silent breath before starting the next clause.",
        ]
    else:
        p_pts.append("Vocal fillers signal hesitation instead of deliberate thinking.")
        s_pts = [
            f"Close your mouth for one silent second whenever you feel “{word}” coming.",
            "Think of the first verb of your next sentence before speaking aloud.",
        ]
    return _issue(
        str(delivery.get("filler_example") or ""),
        problem=headline,
        problem_points=p_pts,
        solution_points=s_pts,
    )


def _pause_issue(delivery: dict[str, Any], min_ms: int = 2500) -> dict[str, Any] | None:
    pause_ms = int(delivery.get("longest_pause_ms") or 0)
    if pause_ms < min_ms:
        return None
    secs = round(pause_ms / 1000.0, 1)
    before = str(delivery.get("pause_before") or "").strip()
    after = str(delivery.get("pause_after") or "").strip()
    quote = f"…{before} [{secs}s silence] {after}…" if (before or after) else ""
    return _issue(
        quote,
        problem=f"You went silent for {secs} seconds mid-answer and lost your thread.",
        problem_points=["Long mid-sentence silence makes it sound like you lost your place."],
        solution_points=[
            "Say: “So what I did next was…” aloud instead of searching in silence.",
            "Before answering, pick three beats in your head: situation, action, result.",
        ],
    )


def _delivery_issue(delivery: dict[str, Any], word_count: int) -> dict[str, Any] | None:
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
    if wpm and wpm > 185 and word_count >= 20:
        return _issue(
            "",
            problem=f"You spoke at ~{round(wpm)} words per minute, which is too fast to follow.",
            problem_points=["Aim for 125–165 WPM so technical details and numbers land clearly."],
            solution_points=[
                "Stop completely at every full stop before starting the next sentence.",
                "Pause one full beat right after you say a number or final result.",
            ],
        )
    if wpm and wpm < 100 and word_count >= 20:
        return _issue(
            "",
            problem=f"You spoke at ~{round(wpm)} words per minute, which drags and sounds hesitant.",
            problem_points=["Aim for 125–165 WPM with fewer stop-start breaks."],
            solution_points=[
                "Know your next sentence before starting it, and deliver it in one steady breath.",
                "Cut extra setup words so you reach your main action faster.",
            ],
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
            problem=f"You looked at the camera only {eye}% of the time.",
            problem_points=["Looking away during key points makes your delivery feel less direct."],
            solution_points=[
                "Look straight at the camera lens whenever you state your action or result.",
                "Turn on “Hide me” on the video preview so your own image doesn't pull your eyes away.",
            ],
        )
    return None


def _last_words(text: str, n: int = 12) -> str:
    words = (text or "").split()
    if not words:
        return ""
    return ("…" if len(words) > n else "") + " ".join(words[-n:])


def _normalize_session_mode(mode: str | None) -> str:
    return "free" if str(mode or "").strip().lower() == "free" else "adaptive"


def _can_ask_followup(session_mode: str, is_followup: bool, followup_index: int) -> bool:
    mode = _normalize_session_mode(session_mode)
    if not is_followup:
        return (FREE_PRACTICE_MAX_FOLLOWUPS > 0) if mode == "free" else (ADAPTIVE_MAX_FOLLOWUPS > 0)
    idx = max(0, int(followup_index or 0))
    if mode == "adaptive":
        return (idx + 1) < ADAPTIVE_MAX_FOLLOWUPS
    return (idx + 1) < FREE_PRACTICE_MAX_FOLLOWUPS


def _extract_answered_followups(turn: dict[str, Any]) -> list[dict[str, Any]]:
    raw_list = turn.get("followups")
    if isinstance(raw_list, list):
        ordered = sorted(
            enumerate(raw_list),
            key=lambda pair: int(pair[1].get("followup_index", pair[0])) if isinstance(pair[1], dict) else pair[0],
        )
        out: list[dict[str, Any]] = []
        for idx, item in ordered:
            if not isinstance(item, dict):
                continue
            ans = str(item.get("answer_text") or "").strip()
            if not ans:
                continue
            out.append(
                {
                    "followup_index": int(item.get("followup_index", idx)),
                    "question": str(item.get("question") or "").strip(),
                    "answer_text": ans,
                    "delivery": item.get("delivery") if isinstance(item.get("delivery"), dict) else {},
                    "feedback": item.get("feedback") if isinstance(item.get("feedback"), dict) else {},
                }
            )
        return out

    legacy_ans = str(turn.get("followup_answer") or "").strip()
    if legacy_ans:
        return [
            {
                "followup_index": 0,
                "question": str(turn.get("followup_question") or "").strip(),
                "answer_text": legacy_ans,
                "delivery": turn.get("followup_delivery") if isinstance(turn.get("followup_delivery"), dict) else {},
                "feedback": turn.get("followup_feedback") if isinstance(turn.get("followup_feedback"), dict) else {},
            }
        ]
    return []


def _build_tags(answer_text: str, delivery: dict[str, Any]) -> list[str]:
    ans = (answer_text or "").strip()
    deliv = delivery or {}
    tags: list[str] = []
    if len(ans.split()) >= 25:
        tags.append("Full response")
    elif ans:
        tags.append("Brief response")
    if deliv.get("wpm"):
        w = round(float(deliv["wpm"]))
        if w > 185 and len(ans.split()) >= 10:
            tags.append("Rushed pace")
        elif w < 105:
            tags.append("Slow pace")
        else:
            tags.append("Steady pace")
    if deliv.get("eye_contact_pct") is not None:
        tags.append("Steady eye contact" if deliv["eye_contact_pct"] >= 80 else "Drifted off-camera")
    return tags[:3]


def _asked_question_keys(question: str, thread_history: list[dict[str, Any]] | None) -> set[str]:
    keys = {_norm_key(question)} if _norm_key(question) else set()
    for entry in thread_history or []:
        if not isinstance(entry, dict):
            continue
        k = _norm_key(str(entry.get("question") or ""))
        if k:
            keys.add(k)
    return keys


def _pick_fallback_followup(
    *,
    question: str,
    answer_text: str,
    has_numbers: bool,
    session_mode: str,
    followup_index: int,
    thread_history: list[dict[str, Any]] | None,
) -> str:
    asked = _asked_question_keys(question, thread_history)
    opening_ans = ""
    if thread_history and isinstance(thread_history[0], dict):
        opening_ans = str(thread_history[0].get("answer_text") or "").strip()

    opening_words = re.findall(r"[a-zA-Z0-9'-]+", opening_ans)
    snippet = " ".join(opening_words[:4]) if len(opening_words) >= 3 else ""

    candidates: list[str] = []
    if not has_numbers:
        candidates.append("What specifically changed or improved as a result of what you did?")
    candidates.extend(
        [
            "What was the toughest trade-off in that situation, and why did you choose that path?",
            (
                f"Earlier you mentioned “{snippet}” — what part of that did you personally own?"
                if snippet and _normalize_session_mode(session_mode) == "free" and followup_index >= 1
                else "What part of that work did you personally own from start to finish?"
            ),
            "How did you verify that your solution actually held up under real constraints?",
            "If you were tackling that same problem again today, what would you do differently?",
            "Who pushed back or had concerns about your approach, and how did you handle it?",
            "What was the biggest risk you noticed early, and how did you mitigate it?",
            "Walk me through the concrete before-and-after impact in one sentence.",
        ]
    )
    for cand in candidates:
        if _norm_key(cand) not in asked:
            return cand
    return f"What measurable outcome or lesson stands out most from step {int(followup_index) + 2}?"


def _fallback_evaluate_fast(
    question: str,
    answer_text: str,
    delivery: dict[str, Any],
    is_followup: bool,
    *,
    session_mode: str = "adaptive",
    followup_index: int = 0,
    thread_history: list[dict[str, Any]] | None = None,
    llm_provider: str | None = None,
) -> dict[str, Any]:
    words = re.findall(r"[a-zA-Z0-9']+", answer_text or "")
    wc = len(words)
    has_numbers = bool(re.search(r"\b\d+(?:%|\s*(?:ms|s|x|k|m|days|weeks|users|people))?", answer_text or "", re.I))
    allow_followup = _can_ask_followup(session_mode, is_followup, followup_index)

    if wc == 0:
        return {
            "no_speech": True,
            "headline": "We didn't hear your answer",
            "issues": [
                _issue(
                    "",
                    problem="No speech was picked up from your microphone.",
                    problem_points=["Your mic stayed silent or browser permission was blocked."],
                    solution_points=[
                        "Check your microphone selection in Settings.",
                        "Confirm the browser has microphone permission, then try again.",
                    ],
                )
            ],
            "what_worked": "",
            "to_sharpen": "Check your microphone permission or input in Settings, then try again.",
            "followup_question": "",
            "spoken_response": "I didn't quite catch you there — check your microphone and give that answer another try.",
        }

    if wc < 8:
        followup = (
            _pick_fallback_followup(
                question=question,
                answer_text=answer_text,
                has_numbers=has_numbers,
                session_mode=session_mode,
                followup_index=followup_index,
                thread_history=thread_history,
            )
            if allow_followup
            else ""
        )
        issue = _issue(
            answer_text.strip(),
            problem=f"That was only {wc} words — not enough to show what you personally did.",
            problem_points=["There isn't enough detail yet for the interviewer to see your role or outcome."],
            solution_points=[
                "Say three clear sentences: the problem you faced, what you personally changed, and the result.",
                "Include at least one specific detail or outcome number.",
            ],
        )
        spoken = f"That was a bit brief. {issue['solution_points'][0]}"
        return {
            "no_speech": False,
            "headline": "Too short to show what you did",
            "issues": [issue],
            "what_worked": "",
            "to_sharpen": issue["fix"],
            "followup_question": followup,
            "spoken_response": spoken,
        }

    issues: list[dict[str, Any]] = []
    if not has_numbers:
        issues.append(
            _issue(
                _last_words(answer_text),
                problem="You ended without saying what changed, so the interviewer can't tell if it worked.",
                problem_points=["There is no measurable outcome or before-and-after proof at the end."],
                solution_points=[
                    "Say: “The result was [your concrete outcome or metric].”",
                    "Example: “The result was cutting weekly report prep from two days to three hours.”",
                ],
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
                problem="Your first sentence is setup, so your result arrives late.",
                problem_points=["Interviewers decide quickly — lead with what you achieved first."],
                solution_points=[
                    "Say your main outcome in your very first sentence.",
                    "Then briefly explain the exact step you took to get there.",
                ],
            )
        )
    elif not has_numbers:
        headline = "Add the result you achieved"
    else:
        headline = "Good substance — fix the delivery"

    followup = (
        _pick_fallback_followup(
            question=question,
            answer_text=answer_text,
            has_numbers=has_numbers,
            session_mode=session_mode,
            followup_index=followup_index,
            thread_history=thread_history,
        )
        if allow_followup
        else ""
    )

    spoken = f"{issues[0]['problem']} {issues[0]['solution_points'][0]}"

    return {
        "no_speech": False,
        "headline": headline,
        "issues": issues[:3],
        "what_worked": "",
        "to_sharpen": issues[0]["fix"],
        "followup_question": followup,
        "spoken_response": spoken,
    }


def _clean_issues(
    raw: Any,
    answer_text: str,
    limit: int = 2,
    max_points: int = 3,
) -> list[dict[str, Any]]:
    """Keep model issues that are well-formed; drop quotes the candidate never actually said."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    norm_answer = re.sub(r"[^a-z0-9 ]", "", (answer_text or "").lower())
    for item in raw:
        if not isinstance(item, dict):
            continue
        raw_problem = str(item.get("problem") or "").strip()
        p_pts = _clean_point_list(
            item.get("problem_points"),
            raw_problem,
            max_points=max_points,
        )
        s_pts = _clean_point_list(
            item.get("solution_points"),
            str(item.get("fix") or ""),
            max_points=max_points,
        )
        if (not raw_problem and not p_pts) or not s_pts:
            continue
        quote = str(item.get("quote") or "").strip().strip("\"“”")
        norm_quote = re.sub(r"[^a-z0-9 ]", "", quote.lower()).strip()
        if norm_quote and norm_quote not in norm_answer:
            quote = ""
        out.append(
            _issue(
                quote,
                problem=raw_problem,
                fix=str(item.get("fix") or ""),
                problem_points=p_pts,
                solution_points=s_pts,
            )
        )
        if len(out) >= limit:
            break
    return out


SHARED_COACHING_GUARDRAILS = (
    "IMPORTANT RULES:\n"
    "1. Write in plain, direct everyday words — never stiff corporate jargon like \"obscures context\", "
    "\"detracts from authority\", \"lacked clarity\", or \"lack of rehearsal\".\n"
    "2. The transcript comes from live speech recognition and often has phonetic typos "
    "(e.g., 'cash' = 'cache', 'landing' = 'naming', or misheard domain acronyms). "
    "Silently read the intended meaning; NEVER quote, complain about, or penalize speech-to-text typos.\n"
    "3. NEVER invent companies, tools, technical terms, subfields, or numbers the candidate never said "
    "(e.g., never assume a broad role like electrical engineering means PCB/circuit design unless they brought it up) — "
    "stay strictly inside what they actually talked about and use [specific detail] or [your number] instead.\n"
    "4. No praise. No generic filler advice like \"be more specific\", \"practice more\", or \"maintain composure\".\n"
)

LIVE_ISSUE_RULES = (
    "Each issue must be anchored in what the candidate actually said and stay crisp and fast to scan:\n"
    '- "quote": copy 4-14 clean VERBATIM words from their answer where the problem happens '
    '(or "" if something is missing entirely or the spot is garbled by STT).\n'
    '- "problem": 1 sharp, plain-English sentence (max 16 words) naming the exact mistake directly.\n'
    '- "problem_points": 1-2 short bullets (max 14 words each) giving the exact missing detail or concrete flaw '
    '(do NOT repeat "problem").\n'
    '- "solution_points": 1-2 concrete bullets (max 22 words each). Bullet 1 MUST be an exact replacement sentence '
    'built strictly from THEIR story (e.g., Say: "I rewrote the import step, cutting load time from [your number] to [your number] seconds."). '
    "Optional bullet 2 is one concrete tactical/delivery fix.\n"
    + SHARED_COACHING_GUARDRAILS
)

DEBRIEF_ISSUE_RULES = (
    "Each issue must be anchored in what the candidate actually said, with clear, plain-English coaching:\n"
    '- "quote": copy 4-14 clean VERBATIM words from their answer where the problem happens '
    '(or "" if something is missing entirely or the spot is garbled by STT).\n'
    '- "problem": 1 crisp, plain-English sentence (max 18 words) naming the core mistake directly.\n'
    '- "problem_points": 1-2 sharp supporting bullets (max 18 words each) with concrete evidence from their answer '
    '(do NOT repeat "problem" and do NOT pad with textbook filler).\n'
    '- "solution_points": 2-3 concrete bullets (max 24 words each). Bullet 1 MUST be a tailored sentence built strictly from THEIR story '
    '(e.g., Say: "..."), followed by 1-2 concrete structural or delivery actions tied to this exact issue.\n'
    + SHARED_COACHING_GUARDRAILS
)


def _strip_followup_from_spoken(spoken: str, followup: str) -> str:
    """Ensure spoken_response stays a concise summary without repeating followup_question."""
    cleaned = " ".join((spoken or "").split()).strip()
    fu = " ".join((followup or "").split()).strip()
    if not cleaned or not fu:
        return cleaned

    lead_in_re = r"(?:\s*(?:here(?:'s| is) (?:a )?follow[- ]?up|follow[- ]?up(?: question)?)\s*:\s*)?"
    exact_pat = re.compile(lead_in_re + re.escape(fu) + r"\s*$", re.I)
    stripped = exact_pat.sub("", cleaned).strip()
    if stripped != cleaned:
        return stripped

    # Also remove embedded/paraphrased trailing follow-up question when it duplicates followup_question.
    fu_tokens = {w for w in _norm_key(fu).split() if len(w) >= 3}
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    if len(parts) >= 2 and parts[-1].rstrip("\"'”’ ").endswith("?"):
        last_tokens = {w for w in _norm_key(parts[-1]).split() if len(w) >= 3}
        if fu_tokens and last_tokens:
            overlap = len(fu_tokens & last_tokens) / max(1, min(len(fu_tokens), len(last_tokens)))
            if overlap >= 0.5:
                prefix = " ".join(parts[:-1]).strip()
                prefix = re.sub(lead_in_re + r"$", "", prefix, flags=re.I).strip()
                if prefix:
                    return prefix
    return cleaned


def _format_thread_history(thread_history: list[dict[str, Any]] | None) -> str:
    if not thread_history:
        return ""
    lines: list[str] = []
    asked: list[str] = []
    for idx, item in enumerate(thread_history):
        if not isinstance(item, dict):
            continue
        q = " ".join(str(item.get("question") or "").split()).strip()
        a = " ".join(str(item.get("answer_text") or "").split()).strip()
        label = "Opening Pitch" if idx == 0 else f"Follow-up {idx}"
        if q:
            asked.append(q)
        if q or a:
            lines.append(f"- {label} Q: {q}\n  {label} A: {a[:500]}")
    if not lines:
        return ""
    asked_block = "\n".join(f"  * {q}" for q in asked)
    return (
        "Conversation so far in this thread:\n"
        + "\n".join(lines)
        + ("\nAlready asked (do NOT repeat or paraphrase):\n" + asked_block if asked_block else "")
        + "\n\n"
    )


def evaluate_answer_fast(
    question: str,
    answer_text: str,
    delivery: dict[str, Any] | None = None,
    role: str = "",
    is_followup: bool = False,
    session_mode: str = "adaptive",
    followup_index: int = 0,
    thread_history: list[dict[str, Any]] | None = None,
    llm_provider: str | None = None,
) -> dict[str, Any]:
    """Return instant, quote-anchored feedback (content from the model, delivery from measurements) + follow-up."""
    mode = _normalize_session_mode(session_mode)
    allow_followup = _can_ask_followup(mode, is_followup, followup_index)
    deliv = delivery or {}
    text = (answer_text or "").strip()
    words = re.findall(r"[a-zA-Z0-9']+", text)
    fallback = _fallback_evaluate_fast(
        question,
        text,
        deliv,
        is_followup=is_followup,
        session_mode=mode,
        followup_index=followup_index,
        thread_history=thread_history,
    )
    if len(words) < 6:
        return fallback

    thread_block = _format_thread_history(thread_history) if mode == "free" else ""

    if not allow_followup:
        followup_rule = (
            'Set "followup_question" to "". '
            'For "spoken_response", write 1-2 short direct spoken sentences (max 30 words total, plain prose only) '
            "naming the #1 content fix and what to say instead."
        )
    elif mode == "free":
        followup_rule = (
            'Set "followup_question" to 1 sharp, natural spoken follow-up question (under 24 words) using clear, everyday spoken English (no dense jargon) and a '
            "depth-then-breadth strategy:\n"
            f"- Depth: Probe 1 level deeper into their MOST RECENT answer ONLY if it left a concrete gap, vague claim, "
            f"or missing outcome — NEVER exceed {FREE_PRACTICE_MAX_CONSECUTIVE_DEPTH} consecutive deep probes on the same sub-topic.\n"
            "- Breadth: Otherwise pivot to the next untouched point or claim from their Opening Pitch, starting with a brief "
            '2-5 word reminder quote (e.g., "Earlier you mentioned [X] — ...") so they do not have to remember earlier wording.\n'
            "- Never repeat or closely paraphrase any question already asked above.\n"
            'For "spoken_response", write 1-2 short natural spoken sentences (max 30 words total, plain prose only) '
            'naming the #1 fix and what to say instead — do NOT include, ask, or repeat "followup_question" inside "spoken_response".'
        )
    else:
        followup_rule = (
            'Set "followup_question" to 1 sharp, natural follow-up question probing a specific claim, gap, or missing outcome in their exact answer (under 22 words), using clear, everyday spoken English (no dense jargon). '
            'For "spoken_response", write 1-2 short natural spoken sentences (max 30 words total, plain prose only) naming the #1 fix and what to say instead — '
            'do NOT include, ask, or repeat the follow-up question inside "spoken_response".'
        )

    prompt = (
        "You are a direct 1-on-1 interview coach giving concise feedback right after a candidate finishes one answer.\n"
        f"Role: {role or 'General interview'}\n"
        f"{thread_block}"
        f"Question asked: {question}\n"
        f"Candidate spoken answer (live transcript, fillers included): {text[:1400]}\n\n"
        "Find the 1-2 most important CONTENT problems (not answering the question, no clear result, vague claim, "
        "no personal role, rambling order). Delivery (fillers, pace, pauses) is measured separately; do not list it.\n"
        + LIVE_ISSUE_RULES
        + f"{followup_rule}\n"
        "Return JSON with exact keys:\n"
        '{"headline": "4-7 word verdict naming the main problem", '
        '"issues": [{"quote": "...", "problem": "...", "problem_points": ["..."], "solution_points": ["..."]}], '
        '"followup_question": "...", "spoken_response": "..."}'
    )
    eval_kwargs: dict[str, Any] = {"tier": "fast", "timeout_s": 9.0, "max_output_tokens": 620}
    if llm_provider is not None:
        eval_kwargs["provider"] = llm_provider
    parsed = _call_gemini_json(prompt, **eval_kwargs)
    content_issues = _clean_issues(
        parsed.get("issues") if isinstance(parsed, dict) else None,
        text,
        limit=2,
        max_points=2,
    )
    if not content_issues:
        return fallback

    issues = content_issues[:2]
    d_issue = _delivery_issue(deliv, len(words))
    if d_issue:
        issues.append(d_issue)

    if not allow_followup:
        followup_out = ""
    else:
        candidate_fu = " ".join(str(parsed.get("followup_question") or "").split()).strip()
        asked_keys = _asked_question_keys(question, thread_history)
        if not candidate_fu or _norm_key(candidate_fu) in asked_keys:
            followup_out = fallback["followup_question"]
        else:
            followup_out = candidate_fu

    spoken_out = _strip_followup_from_spoken(
        str(parsed.get("spoken_response") or "").strip(),
        followup_out,
    )
    if not spoken_out:
        sol_first = (issues[0].get("solution_points") or [issues[0]["fix"]])[0]
        spoken_out = f"{issues[0]['problem']} {sol_first}".strip()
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
        for fu in _extract_answered_followups(t):
            fu_deliv = fu.get("delivery") or {}
            for w, n in (fu_deliv.get("filler_breakdown") or {}).items():
                totals[w] = totals.get(w, 0) + int(n)
            if not example and fu_deliv.get("filler_example"):
                example = str(fu_deliv["filler_example"])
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
    session_mode: str = "adaptive",
) -> dict[str, Any]:
    mode = _normalize_session_mode(session_mode)
    per_q: list[dict[str, Any]] = []
    for t in turns:
        fb = t.get("feedback") or {}
        ans = (t.get("answer_text") or "").strip()
        deliv = t.get("delivery") or {}
        tags = _build_tags(ans, deliv)
        issues = _clean_issues(fb.get("issues"), ans, limit=3, max_points=3) if ans else list(fb.get("issues") or [])

        answered_fus = _extract_answered_followups(t)
        fu_items: list[dict[str, Any]] = []
        for fu in answered_fus:
            fu_ans = fu["answer_text"]
            fu_deliv = fu.get("delivery") or {}
            fu_fb = fu.get("feedback") or {}
            fu_issues = _clean_issues(fu_fb.get("issues"), fu_ans, limit=3, max_points=3)
            if not fu_issues:
                fu_eval = _fallback_evaluate_fast(
                    fu["question"],
                    fu_ans,
                    fu_deliv,
                    is_followup=True,
                    session_mode=mode,
                    followup_index=int(fu.get("followup_index", 0)),
                )
                fu_issues = _clean_issues(fu_eval.get("issues"), fu_ans, limit=3, max_points=3) or list(
                    fu_eval.get("issues") or []
                )
            fu_items.append(
                {
                    "question": fu["question"],
                    "answer_text": fu_ans,
                    "tags": _build_tags(fu_ans, fu_deliv),
                    "issues": fu_issues,
                    "what_was_missing": str(
                        fu_fb.get("to_sharpen")
                        or (fu_issues[0]["fix"] if fu_issues else "Include one specific outcome or number.")
                    ).strip(),
                    "stronger_rewrite": (
                        "Answer the follow-up directly in sentence one, add the exact trade-off or decision you owned, and close with the measurable outcome."
                        if fu_ans
                        else ""
                    ),
                }
            )

        per_q.append(
            {
                "question": t.get("question", ""),
                "answer_text": ans,
                "followup_question": fu_items[0]["question"] if fu_items else "",
                "followup_answer": fu_items[0]["answer_text"] if fu_items else "",
                "followups": fu_items,
                "tags": tags,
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
        "session_mode": mode,
        "overall_impression": overall,
        "strengths": strengths[:2] or ["Completed a full spoken practice session."],
        "priorities": priorities[:3]
        or ["Open each answer with the result in one sentence (“I cut X from A to B”), then explain how."],
        "per_question": per_q,
    }


def _compact_delivery(deliv: dict[str, Any]) -> dict[str, Any]:
    return {
        k: deliv[k]
        for k in ("wpm", "fillers_count", "filler_breakdown", "filler_example", "longest_pause_ms", "eye_contact_pct")
        if deliv.get(k) not in (None, "", {})
    }


def build_full_debrief(
    turns: list[dict[str, Any]],
    role: str = "",
    resume_text: str = "",
    audio_summary: dict[str, Any] | None = None,
    video_review: dict[str, Any] | None = None,
    session_mode: str = "adaptive",
    llm_provider: str | None = None,
) -> dict[str, Any]:
    """Post-interview debrief: quote-anchored problems per question and per follow-up, priorities, and rewrites."""
    mode = _normalize_session_mode(session_mode)
    fallback = _fallback_debrief(turns, audio_summary, video_review, session_mode=mode)
    if not turns:
        return fallback

    compact_turns = []
    for t in turns[:6]:
        deliv = t.get("delivery") or {}
        answered_fus = _extract_answered_followups(t)
        compact_turns.append(
            {
                "question": t.get("question", ""),
                "answer": (t.get("answer_text") or "")[:900],
                "delivery": _compact_delivery(deliv),
                "followups": [
                    {
                        "question": fu["question"],
                        "answer": fu["answer_text"][:600],
                        "delivery": _compact_delivery(fu.get("delivery") or {}),
                    }
                    for fu in answered_fus
                ],
            }
        )

    sc = (audio_summary or {}).get("session_score") or {}
    v_stats = (video_review or {}).get("stats") or {}
    filler_p = _session_filler_priority(turns)

    prompt = (
        "You are a senior hiring manager writing a direct post-interview debrief whose only job is to help the "
        "candidate fix their mistakes next time.\n"
        f"Session mode: {mode}\n"
        f"Role/topic: {role or 'General interview'}\n"
        f"Resume notes: {resume_text[:600] if resume_text else 'None'}\n"
        f"Audio scores (0-100): {json.dumps({k: round(sc[k]) for k in ('overall_score_0_100', 'fluency_score_0_100', 'pace_score_0_100', 'steadiness_score_0_100', 'clarity_score_0_100') if k in sc})}\n"
        f"Camera presence: {json.dumps({k: v_stats[k] for k in ('eye_contact_pct', 'composed_pct') if v_stats.get(k) is not None})}\n"
        f"Q&A turns (each turn has a parent answer and an optional ordered list of answered followups):\n{json.dumps(compact_turns)}\n\n"
        "For each Q&A turn AND separately for each item in its 'followups' array, give up to 3 detailed issues "
        "(content AND delivery) following these rules:\n"
        + DEBRIEF_ISSUE_RULES
        + "CRITICAL ISOLATION RULE: Parent turn 'issues' and 'stronger_rewrite' must ONLY quote and fix the parent 'answer'. "
        "Each follow-up's 'issues' and 'stronger_rewrite' must ONLY quote and fix THAT follow-up's 'answer' "
        "(grounded in established context, never inventing facts, companies, tools, or metrics).\n"
        + "For each turn (and each answered follow-up) write 'stronger_rewrite': how THEIR OWN story/answer would sound fixed, 3-4 sentences, result first "
        "(never invent companies, tools, technical terms, or metrics they did not mention; use [your number] or [specific detail]; '' if the answer was empty).\n"
        "'priorities': up to 3 habits to change next interview, most important first. Each one sentence pattern: "
        "the habit, one real quoted moment from their answers where it happened, and the exact replacement. "
        'Example: Lead with the result: in Q2 you opened with "so basically we had this project where" — open with '
        '"I cut onboarding from two weeks to [your number] days by…" instead.\n'
        "Return JSON with exact keys:\n"
        '{"overall_impression": "2 sentences: the biggest pattern and its fix", '
        '"strengths": ["up to 2 short highlights"], '
        '"priorities": ["..."], '
        '"per_question": [{"tags": ["2-3 short tags"], "issues": [{"quote": "...", "problem": "...", "problem_points": ["..."], "solution_points": ["..."]}], '
        '"what_was_missing": "1 sentence", "stronger_rewrite": "...", '
        '"followups": [{"tags": ["2-3 short tags"], "issues": [{"quote": "...", "problem": "...", "problem_points": ["..."], "solution_points": ["..."]}], '
        '"what_was_missing": "1 sentence", "stronger_rewrite": "..."}]}]}'
    )

    debrief_kwargs: dict[str, Any] = {"tier": "review", "timeout_s": 24.0, "max_output_tokens": 3400}
    if llm_provider is not None:
        debrief_kwargs["provider"] = llm_provider
    parsed = _call_gemini_json(prompt, **debrief_kwargs)
    if isinstance(parsed, dict) and parsed.get("overall_impression"):
        pq_raw = parsed.get("per_question")
        merged_pq: list[dict[str, Any]] = []
        for idx, base_item in enumerate(fallback["per_question"]):
            ai_item = pq_raw[idx] if isinstance(pq_raw, list) and idx < len(pq_raw) and isinstance(pq_raw[idx], dict) else {}
            ai_issues = _clean_issues(ai_item.get("issues"), base_item["answer_text"], limit=3, max_points=3)

            ai_fus_raw = ai_item.get("followups")
            merged_fus: list[dict[str, Any]] = []
            for f_idx, base_fu in enumerate(base_item.get("followups") or []):
                ai_fu = (
                    ai_fus_raw[f_idx]
                    if isinstance(ai_fus_raw, list) and f_idx < len(ai_fus_raw) and isinstance(ai_fus_raw[f_idx], dict)
                    else {}
                )
                ai_fu_issues = _clean_issues(ai_fu.get("issues"), base_fu["answer_text"], limit=3, max_points=3)
                merged_fus.append(
                    {
                        **base_fu,
                        "tags": [
                            str(x).strip()
                            for x in (ai_fu.get("tags") or base_fu["tags"])[:3]
                            if str(x).strip()
                        ],
                        "issues": ai_fu_issues or base_fu["issues"],
                        "what_was_missing": str(
                            ai_fu.get("what_was_missing") or base_fu["what_was_missing"]
                        ).strip(),
                        "stronger_rewrite": str(
                            ai_fu["stronger_rewrite"]
                            if ai_fu.get("stronger_rewrite") is not None
                            else base_fu["stronger_rewrite"]
                        ).strip(),
                    }
                )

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
                    "followups": merged_fus,
                }
            )
        priorities = [str(p).strip() for p in (parsed.get("priorities") or [])[:3] if str(p).strip()]
        # Measured filler habit always leads, unless the model already named that exact word.
        if filler_p and not any(re.search(rf"{re.escape(filler_p[0])}", p, re.I) for p in priorities):
            priorities = [filler_p[1]] + priorities
        return {
            "session_mode": mode,
            "overall_impression": str(parsed["overall_impression"]).strip(),
            "strengths": [str(s).strip() for s in (parsed.get("strengths") or fallback["strengths"])[:2] if str(s).strip()],
            "priorities": priorities[:3] or fallback["priorities"],
            "per_question": merged_pq,
        }

    return fallback
