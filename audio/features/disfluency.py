"""Filler, word-repetition, hedge, and contextual 'so' detection (`audio/features/disfluency.py`)."""

from __future__ import annotations

import re
from typing import Sequence

from audio.schemas import DisfluencyHit, WordToken

CORE_FILLERS: frozenset[str] = frozenset(
    {"um", "uh", "umm", "uhh", "uhm", "er", "erm", "ah", "hmm", "hm", "ehm", "em", "eh", "mm"}
)

# Vocal hesitations in any spelling Whisper produces: "ehm", "emm", "uhhm", "ummmm", "hmmm",
# "ahh", "mhm", and hyphen-joined runs like "um-um". Real words ("am", "him", "hem", "a") never match.
_VOCAL_FILLER_RE = re.compile(r"(?:u+h*m+|u+h+|e+h+m*|e+m+|e+r+m*|a+h+m*|h+m+|m+h*m+)")


def is_vocal_filler(token: str) -> bool:
    """True for a normalized token that is a vocal hesitation (um/uh/ehm/hmm…), however it is spelled."""
    if not token:
        return False
    if token in CORE_FILLERS:
        return True
    parts = [p for p in token.split("-") if p]
    return bool(parts) and all(_VOCAL_FILLER_RE.fullmatch(p) for p in parts)
DISCOURSE_SINGLES: frozenset[str] = frozenset({"like", "basically", "actually", "literally"})
DISCOURSE_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {("you", "know"), ("i", "mean"), ("sort", "of"), ("kind", "of")}
)

SO_GRAMMATICAL_NEXT: frozenset[str] = frozenset(
    {
        "that",
        "much",
        "many",
        "far",
        "long",
        "well",
        "good",
        "fast",
        "hard",
        "big",
        "small",
        "often",
        "soon",
        "bad",
        "high",
        "low",
    }
)
SO_GRAMMATICAL_PREV: frozenset[str] = frozenset(
    {"or", "if", "do", "think", "hope", "guess", "suppose", "told", "said"}
)
REPETITION_ALLOWLIST: frozenset[str] = frozenset({"bye", "ha", "no", "very"})

HEDGE_PHRASES: tuple[str, ...] = (
    "i think",
    "maybe",
    "kind of",
    "sort of",
    "not sure",
    "i guess",
    "probably",
    "hopefully",
    "something like",
)


def normalize_token(word: str) -> str:
    """Lowercase a token and strip leading/trailing punctuation."""
    return re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", word.strip().lower())


def _is_grammatical_so(
    idx: int,
    norm_tokens: list[str],
) -> bool:
    prev_tok = norm_tokens[idx - 1] if idx > 0 else ""
    next_tok = norm_tokens[idx + 1] if idx + 1 < len(norm_tokens) else ""
    if next_tok in SO_GRAMMATICAL_NEXT:
        return True
    if prev_tok in SO_GRAMMATICAL_PREV:
        return True
    if prev_tok == "and" and next_tok == "on":
        return True
    return False


def detect_disfluencies(
    words: Sequence[WordToken],
    utterance_start_ms: int = 0,
    repetition_max_gap_ms: int = 1500,
) -> tuple[DisfluencyHit, ...]:
    """Detect fillers, contextual hesitation 'so', and adjacent word/bigram repetitions."""
    if not words:
        return ()

    norm_tokens = [normalize_token(w.word) for w in words]
    consumed: set[int] = set()
    hits: list[DisfluencyHit] = []

    # 1. Multi-word discourse fillers (matched first to prevent double-counting).
    for idx in range(len(words) - 1):
        if idx in consumed or (idx + 1) in consumed:
            continue
        pair = (norm_tokens[idx], norm_tokens[idx + 1])
        if pair in DISCOURSE_BIGRAMS:
            consumed.add(idx)
            consumed.add(idx + 1)
            hits.append(
                DisfluencyHit(
                    t_ms=words[idx].start_ms,
                    end_ms=words[idx + 1].end_ms,
                    text=f"{pair[0]} {pair[1]}",
                    kind="filler",
                    confidence=min(words[idx].probability, words[idx + 1].probability),
                )
            )

    # 2. Core vocalized fillers & single-word discourse fillers.
    def _is_single_filler(tok: str) -> bool:
        return tok in DISCOURSE_SINGLES or is_vocal_filler(tok)

    for idx, tok in enumerate(norm_tokens):
        if idx in consumed:
            continue
        if _is_single_filler(tok):
            consumed.add(idx)
            hits.append(
                DisfluencyHit(
                    t_ms=words[idx].start_ms,
                    end_ms=words[idx].end_ms,
                    text=tok,
                    kind="filler",
                    confidence=words[idx].probability,
                )
            )

    # 3. Contextual hesitation 'so' (ignore grammatical 'so that', 'so fast', 'think so', etc.).
    for idx, tok in enumerate(norm_tokens):
        if idx in consumed or tok != "so":
            continue
        if _is_grammatical_so(idx, norm_tokens):
            continue

        at_utterance_start = idx == 0 or (words[idx].start_ms - utterance_start_ms <= 250 and idx == 0)
        preceded_by_sentence_end = idx > 0 and words[idx - 1].word.rstrip().endswith((".", "?", "!"))
        pre_gap_ms = (words[idx].start_ms - words[idx - 1].end_ms) if idx > 0 else 0
        post_gap_ms = (words[idx + 1].start_ms - words[idx].end_ms) if idx + 1 < len(words) else 0
        next_is_filler = idx + 1 < len(norm_tokens) and _is_single_filler(norm_tokens[idx + 1])

        if (
            at_utterance_start
            or preceded_by_sentence_end
            or pre_gap_ms >= 300
            or post_gap_ms >= 250
            or next_is_filler
        ):
            consumed.add(idx)
            hits.append(
                DisfluencyHit(
                    t_ms=words[idx].start_ms,
                    end_ms=words[idx].end_ms,
                    text="so",
                    kind="contextual_so",
                    confidence=words[idx].probability,
                )
            )

    # A "repeat" straddling a sentence end ("…reporting system. System.") is a Whisper chunk-edge
    # artifact, not a stutter; real stutters come out as "we we" or "We, we".
    def _ends_sentence(i: int) -> bool:
        return words[i].word.rstrip().endswith((".", "?", "!"))

    # 4. Immediate bigram repetitions (check before single repetitions to avoid double counting).
    rep_consumed: set[int] = set()
    for idx in range(2, len(words) - 1):
        indices = (idx - 2, idx - 1, idx, idx + 1)
        if any(i in consumed or i in rep_consumed for i in indices):
            continue
        first_pair = (norm_tokens[idx - 2], norm_tokens[idx - 1])
        second_pair = (norm_tokens[idx], norm_tokens[idx + 1])
        if first_pair[0] and first_pair[1] and first_pair == second_pair and not _ends_sentence(idx - 1):
            gap_ms = words[idx].start_ms - words[idx - 1].end_ms
            if gap_ms <= repetition_max_gap_ms:
                rep_consumed.update((idx, idx + 1))
                hits.append(
                    DisfluencyHit(
                        t_ms=words[idx].start_ms,
                        end_ms=words[idx + 1].end_ms,
                        text=f"{second_pair[0]} {second_pair[1]}",
                        kind="repetition",
                        confidence=min(words[idx].probability, words[idx + 1].probability),
                    )
                )

    # 5. Immediate single-word repetitions ("we we built").
    for idx in range(1, len(words)):
        if idx in consumed or (idx - 1) in consumed or idx in rep_consumed:
            continue
        curr_tok = norm_tokens[idx]
        prev_tok = norm_tokens[idx - 1]
        if not curr_tok or curr_tok != prev_tok or curr_tok in REPETITION_ALLOWLIST:
            continue
        if _ends_sentence(idx - 1):
            continue
        gap_ms = words[idx].start_ms - words[idx - 1].end_ms
        if gap_ms <= repetition_max_gap_ms:
            rep_consumed.add(idx)
            hits.append(
                DisfluencyHit(
                    t_ms=words[idx].start_ms,
                    end_ms=words[idx].end_ms,
                    text=f"{prev_tok} {curr_tok}",
                    kind="repetition",
                    confidence=words[idx].probability,
                )
            )

    hits.sort(key=lambda h: (h.t_ms, h.kind))
    return tuple(hits)


def count_hedges(words: Sequence[WordToken]) -> int:
    """Count distinct hedge phrase occurrences across normalized transcript text."""
    if not words:
        return 0
    joined = " ".join(tok for tok in (normalize_token(w.word) for w in words) if tok)
    if not joined:
        return 0
    hits = 0
    for phrase in HEDGE_PHRASES:
        hits += len(re.findall(rf"\b{re.escape(phrase)}\b", joined))
    return hits
