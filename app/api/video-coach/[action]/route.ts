import type { NextRequest } from "next/server";
import { createClient } from "@/lib/supabase/server";

export const maxDuration = 60;

const BRIDGE_URL = (process.env.VIDEO_BRIDGE_URL || "http://127.0.0.1:8765").replace(/\/$/, "");
const BRIDGE_TOKEN = (process.env.VIDEO_BRIDGE_TOKEN || "").trim();

const GET_TARGETS: Record<string, string> = {
  health: "/health",
  voices: "/voices",
  "audio-devices": "/audio/devices",
  "audio-state": "/audio/state",
};

const POST_TARGETS: Record<string, string> = {
  "session-start": "/session/start",
  segment: "/session/segment",
  "calibrate-end": "/session/calibrate-end",
  frame: "/frame",
  "audio-chunk": "/audio/chunk",
  tts: "/tts",
  "outfit-check": "/outfit-check",
  modes: "/modes",
  "session-end": "/session/end",
  "parse-resume": "/interview/parse-resume",
  "interview-plan": "/interview/plan",
  "interview-speak": "/interview/speak",
  "turn-start": "/interview/turn-start",
  "turn-finish": "/interview/turn-finish",
};

function offlineResponse() {
  return Response.json(
    {
      ok: false,
      offline: true,
      error:
        "The interview coach backend is waking up or temporarily unavailable. Please retry in a few seconds.",
    },
    { status: 200 }
  );
}

async function forward(method: "GET" | "POST", targetPath: string, req?: NextRequest) {
  try {
    // Attribute usage to the signed-in user when a session exists.
    try {
      const supabase = await createClient();
      const { data } = await supabase.auth.getUser();
      if (data.user?.id) {
        req?.headers.set("X-User-Id", data.user.id);
      }
    } catch {
      // Anonymous callers proceed without identity.
    }

    const headers: Record<string, string> = {};
    if (BRIDGE_TOKEN) {
      headers["X-Internal-Token"] = BRIDGE_TOKEN;
    }
    const forwardedFor = req?.headers.get("x-forwarded-for");
    if (forwardedFor) {
      headers["X-Forwarded-For"] = forwardedFor;
    }
    const sessionId = req?.headers.get("x-session-id");
    if (sessionId) {
      headers["X-Session-Id"] = sessionId;
    }
    const userId = req?.headers.get("x-user-id");
    if (userId) {
      headers["X-User-Id"] = userId;
    }
    const ttsPlaying = req?.headers.get("x-tts-playing");
    if (ttsPlaying) {
      headers["X-TTS-Playing"] = ttsPlaying;
    }
    let body: ArrayBuffer | undefined;

    if (method === "POST" && req) {
      const contentType = req.headers.get("content-type");
      if (contentType) {
        headers["Content-Type"] = contentType;
      }
      const coachSegment = req.headers.get("x-coach-segment");
      if (coachSegment) {
        headers["X-Coach-Segment"] = coachSegment;
      }
      const coachObserving = req.headers.get("x-coach-observing");
      if (coachObserving) {
        headers["X-Coach-Observing"] = coachObserving;
      }
      const buf = await req.arrayBuffer();
      if (buf.byteLength > 0) {
        body = buf;
      }
    }

    const upstream = await fetch(`${BRIDGE_URL}${targetPath}`, {
      method,
      headers,
      body,
      cache: "no-store",
      signal: AbortSignal.timeout(
        targetPath === "/health"
          ? 20000
          : targetPath === "/session/start" ||
              targetPath === "/session/end" ||
              targetPath === "/interview/plan" ||
              targetPath === "/interview/turn-finish"
            ? 55000
            : targetPath === "/tts"
              ? 35000
              : 20000
      ),
    });

    const respContentType = upstream.headers.get("content-type") || "application/json; charset=utf-8";
    if (respContentType.toLowerCase().startsWith("audio/")) {
      const audioBuf = await upstream.arrayBuffer();
      return new Response(audioBuf, {
        status: upstream.status,
        headers: {
          "Content-Type": respContentType,
          "Cache-Control": "no-store",
        },
      });
    }

    const text = await upstream.text();
    return new Response(text, {
      status: upstream.status,
      headers: {
        "Content-Type": respContentType,
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return offlineResponse();
  }
}

export async function GET(req: NextRequest, ctx: { params: Promise<{ action: string }> }) {
  const { action } = await ctx.params;
  const target = GET_TARGETS[action];
  if (!target) {
    return Response.json({ ok: false, error: "Unknown action" }, { status: 404 });
  }
  return forward("GET", target, req);
}

export async function POST(req: NextRequest, ctx: { params: Promise<{ action: string }> }) {
  const { action } = await ctx.params;
  const target = POST_TARGETS[action];
  if (!target) {
    return Response.json({ ok: false, error: "Unknown action" }, { status: 404 });
  }
  return forward("POST", target, req);
}
