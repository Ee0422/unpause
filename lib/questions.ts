"use client";

import { loadHistory } from "@/lib/debriefs";

export interface BankQuestion {
  id: string;
  text: string;
  role: string;
  bookmarked: boolean;
  custom: boolean;
  attempts: number;
  lastPracticedAt: string | null;
}

export interface RetryQueuePayload {
  questions: string[];
  role?: string;
}

interface StoredBankEntry extends BankQuestion {
  hidden?: boolean;
}

export const QUESTION_BANK_KEY = "unpause_question_bank_v1";
export const RECENT_QUESTIONS_KEY = "unpause_recent_questions_v1";
export const RETRY_QUEUE_KEY = "unpause_retry_queue_v1";
export const MAX_RECENT_QUESTIONS = 9;
const MAX_BANK_ITEMS = 120;

export function normQuestion(text: string): string {
  return (text || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function makeId(text: string): string {
  const slug = normQuestion(text).slice(0, 32).replace(/\s+/g, "-");
  let hash = 0;
  for (let i = 0; i < text.length; i++) {
    hash = (hash * 31 + text.charCodeAt(i)) >>> 0;
  }
  return `${slug || "q"}-${hash.toString(36)}`;
}

function readStoredBank(): StoredBankEntry[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(QUESTION_BANK_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeStoredBank(entries: StoredBankEntry[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(
      QUESTION_BANK_KEY,
      JSON.stringify(entries.slice(0, MAX_BANK_ITEMS))
    );
  } catch {
    // Ignore storage quota errors cleanly.
  }
}

function buildMergedMap(): Map<string, StoredBankEntry> {
  const map = new Map<string, StoredBankEntry>();

  for (const item of readStoredBank()) {
    const k = normQuestion(item.text);
    if (!k) continue;
    map.set(k, {
      ...item,
      text: item.text.trim(),
      role: (item.role || "").trim() || "General interview",
      attempts: Number(item.attempts) || 0,
      lastPracticedAt: item.lastPracticedAt || null,
    });
  }

  const history = loadHistory();
  for (const session of history) {
    const pq = session.summary?.debrief?.per_question ?? [];
    for (const qItem of pq) {
      const qText = (qItem.question || "").trim();
      const k = normQuestion(qText);
      if (!k) continue;
      const existing = map.get(k);
      if (existing) {
        if (!existing.role || existing.role === "General interview") {
          existing.role = session.role || existing.role;
        }
        if (
          session.createdAt &&
          (!existing.lastPracticedAt || session.createdAt > existing.lastPracticedAt)
        ) {
          existing.lastPracticedAt = session.createdAt;
        }
        if (existing.attempts === 0) {
          existing.attempts = 1;
        }
      } else {
        map.set(k, {
          id: makeId(qText),
          text: qText,
          role: (session.role || "").trim() || "General interview",
          bookmarked: false,
          custom: false,
          attempts: 1,
          lastPracticedAt: session.createdAt || null,
        });
      }
    }
  }

  return map;
}

function sortBank(entries: StoredBankEntry[]): BankQuestion[] {
  return entries
    .filter((e) => !e.hidden)
    .map(({ hidden: _hidden, ...rest }) => rest)
    .sort((a, b) => {
      if (a.bookmarked !== b.bookmarked) return a.bookmarked ? -1 : 1;
      const ta = a.lastPracticedAt ? Date.parse(a.lastPracticedAt) : 0;
      const tb = b.lastPracticedAt ? Date.parse(b.lastPracticedAt) : 0;
      if (ta !== tb) return tb - ta;
      if (a.custom !== b.custom) return a.custom ? -1 : 1;
      return a.text.localeCompare(b.text);
    });
}

export function loadQuestionBank(): BankQuestion[] {
  return sortBank(Array.from(buildMergedMap().values()));
}

export function getRecentAskedQuestions(): string[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(RECENT_QUESTIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((x): x is string => typeof x === "string" && x.trim().length > 0).slice(-MAX_RECENT_QUESTIONS)
      : [];
  } catch {
    return [];
  }
}

export function recordAskedQuestions(questions: string[], role?: string): void {
  if (typeof window === "undefined") return;
  const cleaned = questions.map((q) => q.replace(/\s+/g, " ").trim()).filter(Boolean);
  if (cleaned.length === 0) return;

  // Update 2-3 session sliding cooldown window.
  const prev = getRecentAskedQuestions();
  const merged = [...prev];
  const seen = new Set(merged.map((q) => normQuestion(q)));
  for (const q of cleaned) {
    const k = normQuestion(q);
    if (!k) continue;
    if (seen.has(k)) {
      const idx = merged.findIndex((item) => normQuestion(item) === k);
      if (idx >= 0) merged.splice(idx, 1);
    }
    seen.add(k);
    merged.push(q);
  }
  try {
    window.localStorage.setItem(
      RECENT_QUESTIONS_KEY,
      JSON.stringify(merged.slice(-MAX_RECENT_QUESTIONS))
    );
  } catch {}

  // Update question bank attempts and timestamps.
  const map = buildMergedMap();
  const nowIso = new Date().toISOString();
  const roleLabel = (role || "").trim() || "General interview";
  for (const q of cleaned) {
    const k = normQuestion(q);
    if (!k) continue;
    const existing = map.get(k);
    if (existing) {
      existing.hidden = false;
      existing.attempts = (existing.attempts || 0) + 1;
      existing.lastPracticedAt = nowIso;
      if (roleLabel !== "General interview") {
        existing.role = roleLabel;
      }
    } else {
      map.set(k, {
        id: makeId(q),
        text: q,
        role: roleLabel,
        bookmarked: false,
        custom: false,
        attempts: 1,
        lastPracticedAt: nowIso,
      });
    }
  }
  writeStoredBank(Array.from(map.values()));
}

export function isQuestionBookmarked(text: string): boolean {
  const k = normQuestion(text);
  if (!k) return false;
  const entry = buildMergedMap().get(k);
  return Boolean(entry && !entry.hidden && entry.bookmarked);
}

export function toggleQuestionBookmark(text: string, role?: string): BankQuestion[] {
  const cleaned = (text || "").replace(/\s+/g, " ").trim();
  const k = normQuestion(cleaned);
  if (!k) return loadQuestionBank();

  const map = buildMergedMap();
  const existing = map.get(k);
  if (existing) {
    existing.hidden = false;
    existing.bookmarked = !existing.bookmarked;
    if (role?.trim() && (!existing.role || existing.role === "General interview")) {
      existing.role = role.trim();
    }
  } else {
    map.set(k, {
      id: makeId(cleaned),
      text: cleaned,
      role: (role || "").trim() || "General interview",
      bookmarked: true,
      custom: false,
      attempts: 0,
      lastPracticedAt: null,
    });
  }
  const all = Array.from(map.values());
  writeStoredBank(all);
  return sortBank(all);
}

export function addCustomQuestion(text: string, role?: string): BankQuestion[] {
  const cleaned = (text || "").replace(/\s+/g, " ").trim();
  const k = normQuestion(cleaned);
  if (!k) return loadQuestionBank();

  const map = buildMergedMap();
  const existing = map.get(k);
  const roleLabel = (role || "").trim() || "Custom drill";
  if (existing) {
    existing.hidden = false;
    existing.bookmarked = true;
    existing.custom = true;
    if (role?.trim()) existing.role = role.trim();
  } else {
    map.set(k, {
      id: makeId(cleaned),
      text: cleaned,
      role: roleLabel,
      bookmarked: true,
      custom: true,
      attempts: 0,
      lastPracticedAt: null,
    });
  }
  const all = Array.from(map.values());
  writeStoredBank(all);
  return sortBank(all);
}

export function removeBankQuestion(textOrId: string): BankQuestion[] {
  const targetNorm = normQuestion(textOrId);
  const map = buildMergedMap();
  for (const [key, entry] of Array.from(map.entries())) {
    if (entry.id === textOrId || (targetNorm && key === targetNorm)) {
      if (entry.custom) {
        map.delete(key);
      } else {
        entry.hidden = true;
        entry.bookmarked = false;
      }
      break;
    }
  }
  const all = Array.from(map.values());
  writeStoredBank(all);
  return sortBank(all);
}

export function setRetryQueue(payload: RetryQueuePayload): void {
  if (typeof window === "undefined") return;
  const qs = payload.questions
    .map((q) => q.replace(/\s+/g, " ").trim())
    .filter(Boolean)
    .slice(0, 5);
  if (qs.length === 0) return;
  try {
    window.sessionStorage.setItem(
      RETRY_QUEUE_KEY,
      JSON.stringify({ questions: qs, role: payload.role?.trim() || "" })
    );
  } catch {}
}

export function consumeRetryQueue(): RetryQueuePayload | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.sessionStorage.getItem(RETRY_QUEUE_KEY);
    if (!raw) return null;
    window.sessionStorage.removeItem(RETRY_QUEUE_KEY);
    const parsed = JSON.parse(raw) as Partial<RetryQueuePayload>;
    if (!Array.isArray(parsed?.questions) || parsed.questions.length === 0) {
      return null;
    }
    const qs = parsed.questions
      .filter((q): q is string => typeof q === "string" && q.trim().length > 0)
      .slice(0, 5);
    if (qs.length === 0) return null;
    return { questions: qs, role: typeof parsed.role === "string" ? parsed.role : "" };
  } catch {
    return null;
  }
}
