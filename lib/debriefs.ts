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
