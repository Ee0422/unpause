"use client";

import type { VideoInterviewerReview } from "@/components/video-coach-camera";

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
  error?: string;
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
  try {
    const res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        role,
        mode,
        voice_id: voiceId || undefined,
        duration_ms: durationMs,
        turns,
        summary,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data?.ok) {
      return { ok: false, error: data?.error ?? "Could not save the session." };
    }
    return { ok: true, id: data.id };
  } catch {
    return { ok: false, error: "Could not reach the server." };
  }
}

/** GET the signed-in user's session history from the database. */
export async function loadHistoryFromCloud(): Promise<SavedDebrief[]> {
  try {
    const res = await fetch("/api/sessions", { cache: "no-store" });
    if (!res.ok) return [];
    const data = await res.json();
    const sessions = Array.isArray(data?.sessions) ? data.sessions : [];
    return sessions.map((s: any) => ({
      id: String(s.id),
      createdAt: String(s.created_at),
      role: String(s.role ?? "Practice interview"),
      summary: {
        debrief: s.debriefs
          ? {
              overall_impression: s.debriefs.overall_impression ?? "",
              strengths: s.debriefs.strengths ?? [],
              priorities: s.debriefs.priorities ?? [],
              per_question: (s.interview_turns ?? []).map((t: any) => ({
                question: t.question,
                answer_text: t.answer_text ?? "",
                followup_question: t.followup_question ?? undefined,
                followup_answer: t.followup_answer ?? undefined,
                followups: t.followups ?? [],
                tags: t.tags ?? [],
                delivery: t.delivery ?? undefined,
                feedback: t.feedback ?? undefined,
              })),
            }
          : null,
        audio: {
          session_score: s.debriefs?.scores ?? null,
          latest_metrics: s.debriefs?.metrics ?? null,
          transcript_text: s.debriefs?.transcript_text ?? null,
        },
        review: s.debriefs?.video_review ?? null,
      },
    }));
  } catch {
    return [];
  }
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
