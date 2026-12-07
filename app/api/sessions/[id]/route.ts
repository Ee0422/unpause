import { createClient } from "@/lib/supabase/server";

/** DELETE /api/sessions/[id] — delete one of the caller's sessions. */
export async function DELETE(
  _request: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const { supabase, user } = await createClient().then(async (supabase) => ({
    supabase,
    user: (await supabase.auth.getUser()).data.user,
  }));
  if (!user) {
    return Response.json({ error: "Sign in first." }, { status: 401 });
  }

  const { id } = await params;
  if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id)) {
    return Response.json({ error: "Invalid session id." }, { status: 400 });
  }

  const { error, count } = await supabase
    .from("interview_sessions")
    .delete({ count: "exact" })
    .eq("id", id)
    .eq("user_id", user.id);

  if (error) {
    console.error("DELETE /api/sessions/[id] failed:", error);
    return Response.json({ error: "Could not delete this session." }, { status: 500 });
  }
  if (!count) {
    return Response.json({ error: "Session not found." }, { status: 404 });
  }
  return Response.json({ ok: true });
}
