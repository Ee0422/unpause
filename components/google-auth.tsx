"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { createClient } from "@/lib/supabase/client";

export function GoogleIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true">
      <path fill="#FFC107" d="M43.6 20.1H42V20H24v8h11.3C33.7 32.7 29.2 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.9 1.2 8 3l5.7-5.7C34.2 6.1 29.4 4 24 4 13 4 4 13 4 24s9 20 20 20 20-9 20-20c0-1.3-.1-2.7-.4-3.9z" />
      <path fill="#FF3D00" d="M6.3 14.7l6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.9 1.2 8 3l5.7-5.7C34.2 6.1 29.4 4 24 4 16.3 4 9.7 8.3 6.3 14.7z" />
      <path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.3 26.7 36 24 36c-5.2 0-9.6-3.3-11.3-8l-6.5 5C9.5 39.6 16.2 44 24 44z" />
      <path fill="#1976D2" d="M43.6 20.1H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C40.9 35.5 44 30.2 44 24c0-1.3-.1-2.7-.4-3.9z" />
    </svg>
  );
}

export function GoogleButton({ label }: { label: string }) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const configured =
    process.env.NEXT_PUBLIC_SUPABASE_URL && process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY;

  const signInWithGoogle = async () => {
    setLoading(true);
    setError(null);
    if (!configured) {
      setError("Sign-in isn't configured yet. Add Supabase keys to .env.local first.");
      setLoading(false);
      return;
    }
    try {
      const supabase = createClient();
      const rawNext = searchParams.get("redirectTo") ?? "";
      const safeNext =
        rawNext.startsWith("/") && !rawNext.startsWith("//") && !rawNext.includes("\\")
          ? rawNext
          : "";
      if (safeNext && safeNext !== "/dashboard") {
        document.cookie = `unpause_auth_next=${encodeURIComponent(safeNext)}; Path=/; Max-Age=600; SameSite=Lax`;
      } else {
        document.cookie = "unpause_auth_next=; Path=/; Max-Age=0; SameSite=Lax";
      }
      const { error } = await supabase.auth.signInWithOAuth({
        provider: "google",
        options: {
          redirectTo: `${location.origin}/auth/callback`,
        },
      });
      if (error) {
        setError("Could not start Google sign-in. Is Supabase configured?");
        setLoading(false);
      }
      // On success the browser is redirected to Google; nothing else to do.
    } catch {
      setError("Could not reach the sign-in service.");
      setLoading(false);
    }
  };

  return (
    <>
      <button
        type="button"
        className="btn btn-google"
        onClick={signInWithGoogle}
        disabled={loading}
      >
        <GoogleIcon />
        {loading ? "Opening Google…" : label}
      </button>
      {error && <p className="small-print auth-google-error">{error}</p>}
    </>
  );
}

export function AuthDivider() {
  return (
    <div className="auth-divider" role="separator">
      <span>or log in with email</span>
    </div>
  );
}

export function AuthSwitch({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <p className="auth-switch">
      {children} <Link href={href}>{href === "/signup" ? "Sign up" : "Log in"}</Link>
    </p>
  );
}
