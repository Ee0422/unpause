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

const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

function isMissingSchemaError(
  err: { code?: string | null; message?: string | null } | null | undefined
): boolean {
  if (!err) return false;
  if (err.code === "PGRST205" || err.code === "42P01") return true;
  const msg = (err.message ?? "").toLowerCase();
  if (
    err.code === "42501" &&
    (msg.includes("permission denied for table") || msg.includes("permission denied for schema"))
  ) {
    return true;
  }
  return msg.includes("could not find the table") || msg.includes("does not exist");
}

function schemaMissingResponse() {
  return Response.json(
    { error: "Cloud session tables are not initialized yet.", code: "SCHEMA_MISSING" },
    { status: 503, headers: NO_STORE_HEADERS }
  );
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
    return Response.json(
      { error: "Sign in to view your sessions." },
      { status: 401, headers: NO_STORE_HEADERS }
    );
  }

  const { data: sessions, error } = await supabase
    .from("interview_sessions")
    .select(
      `id, role, mode, voice_id, duration_ms, created_at,
       interview_turns ( turn_index, question, answer_text, followup_question, followup_answer, followups, tags, delivery, feedback ),
       debriefs ( overall_impression, strengths, priorities, scores, metrics, video_review, transcript_text )`
    )
    .eq("user_id", user.id)
    .order("created_at", { ascending: false });

  if (error) {
    console.error("GET /api/sessions failed:", error);
    if (isMissingSchemaError(error)) return schemaMissingResponse();
    return Response.json(
      { error: "Could not load your sessions." },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
  return Response.json({ ok: true, sessions }, { headers: NO_STORE_HEADERS });
}

/** POST /api/sessions — save a finished session (session + turns + debrief). */
export async function POST(request: Request) {
  const { supabase, user } = await requireUser();
  if (!user) {
    return Response.json(
      { error: "Sign in to save sessions. Signed-out runs are not stored." },
      { status: 401, headers: NO_STORE_HEADERS }
    );
  }

  // Cap the actual body size: a full session with transcript is well under 1 MB.
  const contentLength = Number(request.headers.get("content-length") ?? 0);
  if (contentLength > 1_000_000) {
    return Response.json(
      { error: "Session payload too large." },
      { status: 413, headers: NO_STORE_HEADERS }
    );
  }

  let rawText: string;
  try {
    rawText = await request.text();
  } catch {
    return Response.json(
      { error: "Invalid request body." },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }
  if (rawText.length > 1_000_000) {
    return Response.json(
      { error: "Session payload too large." },
      { status: 413, headers: NO_STORE_HEADERS }
    );
  }

  let payload: SessionPayload;
  try {
    payload = JSON.parse(rawText) as SessionPayload;
  } catch {
    return Response.json(
      { error: "Invalid request body." },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  const turns = Array.isArray(payload.turns)
    ? payload.turns
        .filter(
          (t): t is TurnPayload =>
            Boolean(t) && typeof t === "object" && typeof (t as TurnPayload).question === "string"
        )
        .slice(0, 50)
    : [];
  const summary = payload.summary;
  const hasSummaryContent = Boolean(
    (typeof summary?.debrief?.overall_impression === "string" &&
      summary.debrief.overall_impression.trim().length > 0) ||
      (typeof summary?.audio?.transcript_text === "string" &&
        summary.audio.transcript_text.trim().length > 0) ||
      summary?.audio?.session_score ||
      summary?.review
  );
  if (turns.length === 0 && !hasSummaryContent) {
    return Response.json(
      { error: "Nothing to save: the session has no valid turns." },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  const durationMs =
    typeof payload.duration_ms === "number" && Number.isFinite(payload.duration_ms)
      ? Math.max(0, Math.round(payload.duration_ms))
      : null;

  const { data: sessionRow, error: sessionError } = await supabase
    .from("interview_sessions")
    .insert({
      user_id: user.id,
      role: (payload.role ?? "Practice interview").slice(0, 200),
      mode: payload.mode === "free" ? "free" : "adaptive",
      voice_id: payload.voice_id ?? null,
      duration_ms: durationMs,
    })
    .select("id")
    .single();

  if (sessionError || !sessionRow) {
    console.error("POST /api/sessions session insert failed:", sessionError);
    if (isMissingSchemaError(sessionError)) return schemaMissingResponse();
    return Response.json(
      { error: "Could not save this session." },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
  const sessionId = sessionRow.id as string;

  if (turns.length > 0) {
    const turnRows = turns.map((t, i) => ({
      session_id: sessionId,
      turn_index: i,
      question: String(t.question ?? "").slice(0, 4000),
      answer_text: typeof t.answer_text === "string" ? t.answer_text.slice(0, 20000) : null,
      followup_question:
        typeof t.followup_question === "string" ? t.followup_question.slice(0, 4000) : null,
      followup_answer:
        typeof t.followup_answer === "string" ? t.followup_answer.slice(0, 20000) : null,
      followups: Array.isArray(t.followups) ? t.followups.slice(0, 20) : [],
      tags: Array.isArray(t.tags)
        ? t.tags.filter((x): x is string => typeof x === "string").slice(0, 40)
        : [],
      delivery: t.delivery ?? null,
      feedback: t.feedback ?? null,
    }));
    const { error: turnsError } = await supabase.from("interview_turns").insert(turnRows);
    if (turnsError) {
      console.error("POST /api/sessions turns insert failed:", turnsError);
      await supabase.from("interview_sessions").delete().eq("id", sessionId);
      if (isMissingSchemaError(turnsError)) return schemaMissingResponse();
      return Response.json(
        { error: "Could not save this session." },
        { status: 500, headers: NO_STORE_HEADERS }
      );
    }
  }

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
    transcript_text:
      typeof summary?.audio?.transcript_text === "string"
        ? summary.audio.transcript_text.slice(0, 120000)
        : null,
  });
  if (debriefError) {
    console.error("POST /api/sessions debrief insert failed:", debriefError);
    await supabase.from("interview_sessions").delete().eq("id", sessionId);
    if (isMissingSchemaError(debriefError)) return schemaMissingResponse();
    return Response.json(
      { error: "Could not save this session." },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }

  return Response.json({ ok: true, id: sessionId }, { headers: NO_STORE_HEADERS });
}

/** DELETE /api/sessions — delete every session (and cascading turns/debriefs). */
export async function DELETE() {
  const { supabase, user } = await requireUser();
  if (!user) {
    return Response.json({ error: "Sign in first." }, { status: 401, headers: NO_STORE_HEADERS });
  }
  const { error } = await supabase.from("interview_sessions").delete().eq("user_id", user.id);
  if (error) {
    console.error("DELETE /api/sessions failed:", error);
    if (isMissingSchemaError(error)) return schemaMissingResponse();
    return Response.json(
      { error: "Could not delete your sessions." },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
  return Response.json({ ok: true }, { headers: NO_STORE_HEADERS });
}
