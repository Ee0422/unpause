"use client";

import { useState } from "react";
import { createClient } from "@/lib/supabase/client";

export function EmailPasswordForm({
  mode,
  onSuccess,
  submitLabel,
}: {
  mode: "login" | "signup";
  onSuccess: (email: string) => void;
  submitLabel: string;
}) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [needsConfirm, setNeedsConfirm] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const configured =
        process.env.NEXT_PUBLIC_SUPABASE_URL && process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY;
      if (!configured) {
        setError("Email sign-in isn't configured yet. Add Supabase keys to .env.local first.");
        setLoading(false);
        return;
      }
      const supabase = createClient();

      if (mode === "signup") {
        const { data, error } = await supabase.auth.signUp({
          email,
          password,
          options: {
            emailRedirectTo: `${location.origin}/auth/callback`,
          },
        });
        if (error) {
          setError(prettyError(error.message));
          setLoading(false);
          return;
        }
        // If email confirmation is on, there is no session yet.
        if (!data.session) {
          setNeedsConfirm(true);
          setLoading(false);
          return;
        }
        onSuccess(email);
      } else {
        const { data, error } = await supabase.auth.signInWithPassword({ email, password });
        if (error) {
          setError(prettyError(error.message));
          setLoading(false);
          return;
        }
        onSuccess(data.user?.email ?? email);
      }
    } catch {
      setError("Could not reach the sign-in service.");
      setLoading(false);
    }
  };

  if (needsConfirm) {
    return (
      <div className="email-confirm" role="status">
        <p className="lede" style={{ fontSize: 16 }}>
          One more step: check your inbox.
        </p>
        <p className="small-print" style={{ marginTop: 10 }}>
          We sent a confirmation link to <strong>{email}</strong>. Click it, then log in again.
        </p>
      </div>
    );
  }

  return (
    <form className="email-form" onSubmit={submit}>
      <div className="field">
        <label htmlFor="email">Email</label>
        <input
          id="email"
          name="email"
          type="email"
          autoComplete="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
        />
      </div>
      <div className="field">
        <label htmlFor="password">Password</label>
        <input
          id="password"
          name="password"
          type="password"
          autoComplete={mode === "signup" ? "new-password" : "current-password"}
          minLength={8}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
        />
        <p className="small-print field-help">
          {mode === "signup"
            ? "Eight characters or more."
            : "Eight characters or more. Forgot it? Use Continue with Google or contact us."}
        </p>
      </div>

      {error && <p className="small-print auth-google-error">{error}</p>}

      <button type="submit" className="btn btn-solid" disabled={loading}>
        {loading ? "One moment…" : submitLabel}
      </button>
    </form>
  );
}

/** Translate Supabase's terse errors into plain English. */
function prettyError(message: string) {
  const m = message.toLowerCase();
  if (m.includes("invalid login credentials")) return "Wrong email or password. Try again.";
  if (m.includes("already registered")) return "That email already has an account. Log in instead.";
  if (m.includes("at least 6 characters") || m.includes("password"))
    return "Password must be at least 8 characters.";
  if (m.includes("rate limit")) return "Too many attempts. Wait a minute and try again.";
  if (m.includes("confirm")) return "Confirm your email first, then log in.";
  return message;
}
