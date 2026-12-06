import { createClient } from "@/lib/supabase/server";

interface TurnPayload {
  question: string;
  answer_text?: string;
  followup_question?: string;
  followup_answer?: string;
  followups?: unknown[];
  tags?: string[];
  delivery?: unknown;
  feedback?: unknown;
}

interface SessionPayload {
  role?: string;
  mode?: "adaptive" | "free";
  voice_id?: string;
  duration_ms?: number;
  turns: TurnPayload[];
  summary?: {
    debrief?: {
      overall_impression?: string;
      strengths?: string[];
      priorities?: string[];
    } | null;
    audio?: {
      session_score?: unknown;
      latest_metrics?: unknown;
      transcript_text?: string;
    } | null;
    review?: unknown;
  } | null;
}

async function requireUser() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  return { supabase, user };
}

/** GET /api/sessions — the caller's sessions, newest first, with turns + debrief. */
export async function GET() {
  const { supabase, user } = await requireUser();
  if (!user) {
    return Response.json({ error: "Sign in to view your sessions." }, { status: 401 });
  }

  const { data: sessions, error } = await supabase
    .from("interview_sessions")
    .select(
      `id, role, mode, voice_id, duration_ms, created_at,
       interview_turns ( turn_index, question, answer_text, followup_question, followup_answer, followups, tags, delivery, feedback ),
       debriefs ( overall_impression, strengths, priorities, scores, metrics, video_review, transcript_text )`
    )
    .order("created_at", { ascending: false });

  if (error) {
    return Response.json({ error: error.message }, { status: 500 });
  }
  return Response.json({ ok: true, sessions });
}

/** POST /api/sessions — save a finished session (session + turns + debrief). */
export async function POST(request: Request) {
  const { supabase, user } = await requireUser();
  if (!user) {
    return Response.json(
      { error: "Sign in to save sessions. Signed-out runs are not stored." },
      { status: 401 }
    );
  }

  // Cap the body: a full session with transcript is well under 1 MB.
  const contentLength = Number(request.headers.get("content-length") ?? 0);
  if (contentLength > 1_000_000) {
    return Response.json({ error: "Session payload too large." }, { status: 413 });
  }

  let payload: SessionPayload;
  try {
    payload = (await request.json()) as SessionPayload;
  } catch {
    return Response.json({ error: "Invalid request body." }, { status: 400 });
  }

  const turns = Array.isArray(payload.turns)
    ? payload.turns.filter(
        (t): t is TurnPayload =>
          Boolean(t) && typeof t === "object" && typeof (t as TurnPayload).question === "string"
      )
    : [];
  if (turns.length === 0) {
    return Response.json(
      { error: "Nothing to save: the session has no valid turns." },
      { status: 400 }
    );
  }

  const { data: sessionRow, error: sessionError } = await supabase
    .from("interview_sessions")
    .insert({
      user_id: user.id,
      role: (payload.role ?? "Practice interview").slice(0, 200),
      mode: payload.mode === "free" ? "free" : "adaptive",
      voice_id: payload.voice_id ?? null,
      duration_ms: payload.duration_ms ?? null,
    })
    .select("id")
    .single();

  if (sessionError || !sessionRow) {
    return Response.json(
      { error: sessionError?.message ?? "Could not create the session." },
      { status: 500 }
    );
  }
  const sessionId = sessionRow.id as string;

  const turnRows = turns.map((t, i) => ({
    session_id: sessionId,
    turn_index: i,
    question: String(t.question ?? "").slice(0, 4000),
    answer_text: t.answer_text ?? null,
    followup_question: t.followup_question ?? null,
    followup_answer: t.followup_answer ?? null,
    followups: t.followups ?? [],
    tags: Array.isArray(t.tags) ? t.tags.slice(0, 40) : [],
    delivery: t.delivery ?? null,
    feedback: t.feedback ?? null,
  }));
  const { error: turnsError } = await supabase.from("interview_turns").insert(turnRows);
  if (turnsError) {
    await supabase.from("interview_sessions").delete().eq("id", sessionId);
    return Response.json({ error: turnsError.message }, { status: 500 });
  }

  const summary = payload.summary;
  const asStringArray = (v: unknown): string[] =>
    Array.isArray(v) ? v.filter((x): x is string => typeof x === "string").slice(0, 50) : [];
  const strengths = asStringArray(summary?.debrief?.strengths);
  const priorities = asStringArray(summary?.debrief?.priorities);
  const { error: debriefError } = await supabase.from("debriefs").insert({
    session_id: sessionId,
    overall_impression: summary?.debrief?.overall_impression ?? null,
    strengths,
    priorities,
    scores: summary?.audio?.session_score ?? null,
    metrics: summary?.audio?.latest_metrics ?? null,
    video_review: summary?.review ?? null,
    transcript_text: summary?.audio?.transcript_text ?? null,
  });
  if (debriefError) {
    await supabase.from("interview_sessions").delete().eq("id", sessionId);
    return Response.json({ error: debriefError.message }, { status: 500 });
  }

  return Response.json({ ok: true, id: sessionId });
}

/** DELETE /api/sessions — delete every session (and cascading turns/debriefs). */
export async function DELETE() {
  const { supabase, user } = await requireUser();
  if (!user) {
    return Response.json({ error: "Sign in first." }, { status: 401 });
  }
  const { error } = await supabase.from("interview_sessions").delete().eq("user_id", user.id);
  if (error) {
    return Response.json({ error: error.message }, { status: 500 });
  }
  return Response.json({ ok: true });
}
