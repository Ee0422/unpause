"use client";

import type { VideoInterviewerReview } from "@/components/video-coach-camera";
import { createClient } from "@/lib/supabase/client";

/** One concrete mistake: the exact words, bulleted issues, and bulleted solutions. */
export interface FeedbackIssue {
  quote: string;
  problem: string;
  fix: string;
  problem_points?: string[];
  solution_points?: string[];
}

export interface DebriefFollowupItem {
  question: string;
  answer_text: string;
  tags?: string[];
  issues?: FeedbackIssue[];
  what_was_missing?: string;
  stronger_rewrite?: string;
}

export interface DebriefQuestionItem {
  question: string;
  issues?: FeedbackIssue[];
  answer_text: string;
  followup_question?: string;
  followup_answer?: string;
  followups?: DebriefFollowupItem[];
  tags: string[];
  what_worked: string;
  what_was_missing: string;
  stronger_rewrite: string;
}

export interface InterviewDebrief {
  session_mode?: "free" | "adaptive";
  overall_impression: string;
  strengths: string[];
  priorities: string[];
  per_question: DebriefQuestionItem[];
}

export interface SessionScore {
  overall_score_0_100: number;
  fluency_score_0_100: number;
  pace_score_0_100: number;
  steadiness_score_0_100: number;
  clarity_score_0_100: number;
}

export interface TelemetryPoint {
  t_ms: number;
  wpm: number;
  articulation_wpm?: number;
  fillers_per_min?: number;
  longest_pause_ms?: number;
  pitch_std_semitones?: number;
  rms_drop_db?: number;
  clarity_score_0_100?: number;
  has_sufficient_speech: boolean;
}

export interface PauseEvent {
  start_ms: number;
  end_ms: number;
  duration_ms: number;
}

export interface AudioDeliveryDetails {
  telemetry: TelemetryPoint[];
  pauses: PauseEvent[];
  longest_pause_ms: number;
  total_pauses: number;
  filler_breakdown: Record<string, number>;
  total_fillers: number;
  avg_wpm: number | null;
  fillers_per_min: number;
}

export interface LiveCameraStats {
  enabled?: boolean;
  calibrating?: boolean;
  eye_contact_pct: number | null;
  composed_pct: number | null;
}

export interface LiveMetricsSnapshot {
  has_sufficient_speech?: boolean;
  pace?: { wpm: number; passed?: boolean; score_0_100: number };
  fluency?: { fillers_per_min: number; longest_pause_ms: number; passed?: boolean; score_0_100: number };
  steadiness?: { rms_drop_db: number; pitch_std_semitones: number; passed?: boolean; score_0_100: number };
  clarity?: { passed?: boolean; score_0_100: number };
}

export interface SessionSummary {
  debrief: InterviewDebrief | null;
  audio: {
    session_score?: SessionScore | null;
    latest_metrics?: LiveMetricsSnapshot | null;
    details?: AudioDeliveryDetails | null;
    transcript_text?: string;
    word_count?: number;
  } | null;
  review: VideoInterviewerReview | null;
}

export interface SavedDebrief {
  id: string;
  createdAt: string;
  role: string;
  summary: SessionSummary;
}

export const HISTORY_STORAGE_KEY = "unpause_debrief_history_v1";
export const MAX_SAVED_DEBRIEFS = 10;

/** Fired on window by the practice room whenever its phase changes. */
export const ROOM_PHASE_EVENT = "unpause:room-phase";

/** Dispatched by sidebar navigation when leaving an active interview. */
export const ROOM_EXIT_REQUEST_EVENT = "unpause:room-exit-request";

export interface RoomExitRequestDetail {
  action: "save" | "discard";
  onDone: () => void;
}

export function loadHistory(): SavedDebrief[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function persistHistory(items: SavedDebrief[]) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(items.slice(0, MAX_SAVED_DEBRIEFS)));
  } catch {
    // Ignore quota errors cleanly.
  }
}

/**
 * Is the Supabase auth layer configured? When it is, signed-in users get
 * server-backed history; signed-out users practice without any saving.
 */
export function isAuthConfigured(): boolean {
  return Boolean(
    process.env.NEXT_PUBLIC_SUPABASE_URL && process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY
  );
}

export interface CloudSaveResult {
  ok: boolean;
  id?: string;
  unauthorized?: boolean;
  schemaUnavailable?: boolean;
  error?: string;
}

export type CloudHistoryResult =
  | { status: "ok"; items: SavedDebrief[] }
  | { status: "unauthenticated" }
  | { status: "local_fallback" }
  | { status: "error"; error: string };

/**
 * Strip transient/high-volume fields (`audio.details`, `audio.summary`,
 * `audio.alerts`, duplicated `debrief.per_question`) so POST /api/sessions
 * stays compact and never trips the 1 MB limit.
 */
function compactSummaryForCloud(summary: SessionSummary) {
  return {
    debrief: summary.debrief
      ? {
          overall_impression: summary.debrief.overall_impression,
          strengths: summary.debrief.strengths,
          priorities: summary.debrief.priorities,
        }
      : null,
    audio: summary.audio
      ? {
          session_score: summary.audio.session_score ?? null,
          latest_metrics: summary.audio.latest_metrics ?? null,
          transcript_text: summary.audio.transcript_text,
        }
      : null,
    review: summary.review ?? null,
  };
}

/** Attempt one Supabase session refresh when an API call returns 401. */
async function tryRefreshBrowserSession(): Promise<boolean> {
  if (!isAuthConfigured() || typeof window === "undefined") return false;
  try {
    const supabase = createClient();
    const { data, error } = await supabase.auth.refreshSession();
    return Boolean(!error && data.session);
  } catch {
    return false;
  }
}

/** POST a finished session to /api/sessions (signed-in users only). */
export async function saveSessionToCloud(
  role: string,
  mode: "adaptive" | "free",
  voiceId: string,
  durationMs: number,
  turns: Array<Record<string, unknown>>,
  summary: SessionSummary
): Promise<CloudSaveResult> {
  const safeDurationMs = Number.isFinite(durationMs)
    ? Math.max(0, Math.round(durationMs))
    : undefined;
  const body = JSON.stringify({
    role,
    mode,
    voice_id: voiceId || undefined,
    duration_ms: safeDurationMs,
    turns,
    summary: compactSummaryForCloud(summary),
  });

  const postOnce = () =>
    fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });

  try {
    let res = await postOnce();
    if (res.status === 401 && (await tryRefreshBrowserSession())) {
      res = await postOnce();
    }
    const data = await res.json().catch(() => null);
    if (!res.ok || !data?.ok) {
      if (res.status === 503 && data?.code === "SCHEMA_MISSING") {
        return {
          ok: false,
          schemaUnavailable: true,
          error:
            typeof data?.error === "string"
              ? data.error
              : "Cloud storage is not initialized yet.",
        };
      }
      return {
        ok: false,
        unauthorized: res.status === 401,
        error:
          typeof data?.error === "string"
            ? data.error
            : res.status === 413
              ? "Session is too large to save."
              : "Could not save the session.",
      };
    }
    return { ok: true, id: data.id };
  } catch {
    return { ok: false, error: "Could not reach the server." };
  }
}

/** Normalize raw Supabase `/api/sessions` rows into sorted `SavedDebrief` entries. */
export function mapCloudSessionsToDebriefs(sessions: unknown[]): SavedDebrief[] {
  if (!Array.isArray(sessions)) return [];
  return sessions
    .filter((s): s is Record<string, any> => Boolean(s && typeof s === "object"))
    .map((s) => {
      const deb = Array.isArray(s.debriefs) ? s.debriefs[0] : s.debriefs;
      const rawTurns = Array.isArray(s.interview_turns) ? [...s.interview_turns] : [];
      rawTurns.sort((a: any, b: any) => Number(a?.turn_index ?? 0) - Number(b?.turn_index ?? 0));

      return {
        id: String(s.id),
        createdAt: String(s.created_at),
        role: String(s.role ?? "Practice interview"),
        summary: {
          debrief: deb
            ? {
                session_mode: s.mode === "free" ? "free" : "adaptive",
                overall_impression: typeof deb.overall_impression === "string" ? deb.overall_impression : "",
                strengths: Array.isArray(deb.strengths) ? deb.strengths : [],
                priorities: Array.isArray(deb.priorities) ? deb.priorities : [],
                per_question: rawTurns.map((t: any): DebriefQuestionItem => {
                  const fb = t?.feedback && typeof t.feedback === "object" ? t.feedback : null;
                  return {
                    question: String(t?.question ?? ""),
                    answer_text: typeof t?.answer_text === "string" ? t.answer_text : "",
                    followup_question:
                      typeof t?.followup_question === "string" ? t.followup_question : undefined,
                    followup_answer:
                      typeof t?.followup_answer === "string" ? t.followup_answer : undefined,
                    followups: Array.isArray(t?.followups) ? t.followups : [],
                    tags: Array.isArray(t?.tags) ? t.tags : [],
                    issues: Array.isArray(fb?.issues) ? fb.issues : [],
                    what_worked: typeof fb?.what_worked === "string" ? fb.what_worked : "",
                    what_was_missing:
                      typeof fb?.what_was_missing === "string"
                        ? fb.what_was_missing
                        : typeof fb?.to_sharpen === "string"
                          ? fb.to_sharpen
                          : "",
                    stronger_rewrite:
                      typeof fb?.stronger_rewrite === "string" ? fb.stronger_rewrite : "",
                  };
                }),
              }
            : null,
          audio: {
            session_score: deb?.scores ?? null,
            latest_metrics: deb?.metrics ?? null,
            transcript_text: typeof deb?.transcript_text === "string" ? deb.transcript_text : undefined,
          },
          review: deb?.video_review ?? null,
        },
      };
    });
}

/**
 * Fetch the signed-in user's session history with explicit auth & error states
 * so callers never confuse a 500 or network failure with an empty history.
 */
export async function fetchCloudHistory(): Promise<CloudHistoryResult> {
  try {
    let res = await fetch("/api/sessions", { cache: "no-store" });
    if (res.status === 401 && (await tryRefreshBrowserSession())) {
      res = await fetch("/api/sessions", { cache: "no-store" });
    }
    if (res.status === 401) {
      return { status: "unauthenticated" };
    }
    const data = await res.json().catch(() => null);
    if (res.status === 503 && data?.code === "SCHEMA_MISSING") {
      return { status: "local_fallback" };
    }
    if (!res.ok || !data?.ok) {
      return {
        status: "error",
        error:
          typeof data?.error === "string"
            ? data.error
            : "Could not load your saved sessions.",
      };
    }
    const sessions = Array.isArray(data.sessions) ? data.sessions : [];
    return { status: "ok", items: mapCloudSessionsToDebriefs(sessions) };
  } catch {
    return {
      status: "error",
      error: "Could not reach the server to load your sessions.",
    };
  }
}

/** GET the signed-in user's session history from the database. */
export async function loadHistoryFromCloud(): Promise<SavedDebrief[]> {
  const result = await fetchCloudHistory();
  return result.status === "ok" ? result.items : [];
}

/** Upload a browser-only `SavedDebrief` entry to the signed-in user's account. */
export async function syncLocalDebriefToCloud(entry: SavedDebrief): Promise<CloudSaveResult> {
  const mode: "adaptive" | "free" =
    entry.summary.debrief?.session_mode === "free" ? "free" : "adaptive";
  const perQ = entry.summary.debrief?.per_question ?? [];
  const turns: Array<Record<string, unknown>> = perQ.map((qItem) => ({
    question: qItem.question,
    answer_text: qItem.answer_text ?? "",
    followup_question: qItem.followup_question ?? null,
    followup_answer: qItem.followup_answer ?? null,
    followups: qItem.followups ?? [],
    tags: qItem.tags ?? [],
    delivery: null,
    feedback: {
      what_worked: qItem.what_worked ?? "",
      what_was_missing: qItem.what_was_missing ?? "",
      stronger_rewrite: qItem.stronger_rewrite ?? "",
      issues: qItem.issues ?? [],
    },
  }));
  const fallbackRole = mode === "free" ? "Free practice" : "Practice interview";
  return saveSessionToCloud(
    entry.role?.trim() || fallbackRole,
    mode,
    "",
    0,
    turns,
    entry.summary
  );
}

/** DELETE one session by id (signed-in users only). */
export async function deleteSessionFromCloud(id: string): Promise<boolean> {
  try {
    const res = await fetch(`/api/sessions/${id}`, { method: "DELETE" });
    return res.ok;
  } catch {
    return false;
  }
}

/** DELETE every session for the signed-in user. */
export async function deleteAllSessionsFromCloud(): Promise<boolean> {
  try {
    const res = await fetch("/api/sessions", { method: "DELETE" });
    return res.ok;
  } catch {
    return false;
  }
}

export function fmtDateLabel(iso: string) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  } catch {
    return "Recent";
  }
}

export function normalizeFollowups(item: DebriefQuestionItem): DebriefFollowupItem[] {
  if (Array.isArray(item.followups)) {
    return item.followups.filter((fu) => Boolean(fu && (fu.answer_text || "").trim()));
  }
  const legacyQ = (item.followup_question || "").trim();
  const legacyA = (item.followup_answer || "").trim();
  if (legacyQ && legacyA) {
    return [
      {
        question: legacyQ,
        answer_text: legacyA,
        tags: [],
        issues: [],
        what_was_missing: "",
        stronger_rewrite: "",
      },
    ];
  }
  return [];
}

export function questionCount(item: SavedDebrief): number {
  const perQuestion = item.summary.debrief?.per_question ?? [];
  return perQuestion.reduce((total, q) => total + 1 + normalizeFollowups(q).length, 0);
}
