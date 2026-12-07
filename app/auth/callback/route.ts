import { NextResponse, type NextRequest } from "next/server";
import { createClient } from "@/lib/supabase/server";

export async function GET(request: NextRequest) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");

  let cookieNext = "";
  const rawCookie = request.cookies.get("unpause_auth_next")?.value;
  if (rawCookie) {
    try {
      cookieNext = decodeURIComponent(rawCookie);
    } catch {
      cookieNext = "";
    }
  }

  const rawNext = searchParams.get("next") ?? (cookieNext || "/dashboard");
  const safeNext =
    rawNext.startsWith("/") && !rawNext.startsWith("//") && !rawNext.includes("\\")
      ? rawNext
      : "/dashboard";

  const forwardedHost = request.headers.get("x-forwarded-host");
  const isLocalEnv = process.env.NODE_ENV === "development";
  const baseOrigin = !isLocalEnv && forwardedHost ? `https://${forwardedHost}` : origin;

  if (code) {
    const supabase = await createClient();
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (!error) {
      const res = NextResponse.redirect(`${baseOrigin}${safeNext}`);
      res.cookies.set("unpause_auth_next", "", { path: "/", maxAge: 0 });
      return res;
    }
  }

  return NextResponse.redirect(`${baseOrigin}/login`);
}
