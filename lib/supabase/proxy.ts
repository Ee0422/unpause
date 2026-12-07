import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";

export async function updateSession(request: NextRequest) {
  // Without Supabase env vars the auth layer is disabled: everything renders,
  // nothing is protected. The pages themselves guard their Supabase calls.
  if (!process.env.NEXT_PUBLIC_SUPABASE_URL || !process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY) {
    return NextResponse.next({ request });
  }

  // Skip external Supabase auth checks on high-frequency live coaching streams & polls
  // (/api/video-coach/audio-chunk, /frame, /audio-state) so guest/signed-in audio never stalls.
  if (request.nextUrl.pathname.startsWith("/api/video-coach/")) {
    return NextResponse.next({ request });
  }

  // If Supabase ever falls back to Site URL (`/?code=...`) instead of `/auth/callback`,
  // forward the PKCE code to `/auth/callback` so sign-in still completes cleanly.
  if (request.nextUrl.pathname === "/" && request.nextUrl.searchParams.has("code")) {
    const callbackUrl = request.nextUrl.clone();
    callbackUrl.pathname = "/auth/callback";
    return NextResponse.redirect(callbackUrl);
  }

  let supabaseResponse = NextResponse.next({ request });

  const supabase = createServerClient(
    process.env.NEXT_PUBLIC_SUPABASE_URL!,
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY!,
    {
      cookies: {
        getAll() {
          return request.cookies.getAll();
        },
        setAll(cookiesToSet, headers) {
          cookiesToSet.forEach(({ name, value }) => request.cookies.set(name, value));
          supabaseResponse = NextResponse.next({ request });
          cookiesToSet.forEach(({ name, value, options }) =>
            supabaseResponse.cookies.set(name, value, options)
          );
          if (headers) {
            Object.entries(headers).forEach(([k, v]) => supabaseResponse.headers.set(k, v));
          }
        },
      },
    }
  );

  // Do not run code between createServerClient and getClaims().
  const { data } = await supabase.auth.getClaims();
  const user = data?.claims;

  // Login is optional for practicing (/practice, /dashboard, /history, /api/video-coach/*)
  // so guests and hackathon judges can try Unpause immediately, while database session
  // persistence (/api/sessions*) remains strictly locked behind authentication.
  const isProtectedApi = request.nextUrl.pathname.startsWith("/api/sessions");

  if (!user && isProtectedApi) {
    return NextResponse.json(
      { error: "Sign in to access saved sessions." },
      { status: 401 }
    );
  }

  return supabaseResponse;
}
