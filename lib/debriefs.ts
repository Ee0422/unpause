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

export interface DebriefQuestionItem {
  question: string;
  issues?: FeedbackIssue[];
  answer_text: string;
  followup_question: string;
  followup_answer: string;
  tags: string[];
  what_worked: string;
  what_was_missing: string;
  stronger_rewrite: string;
}

export interface InterviewDebrief {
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

export function questionCount(item: SavedDebrief): number {
  return item.summary.debrief?.per_question?.length ?? 0;
}
