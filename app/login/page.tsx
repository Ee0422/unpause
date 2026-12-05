"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

export default function Login() {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    router.push("/dashboard");
  };

  return (
    <div className="container">
      <div className="auth-grid">
        <form className="auth-card" onSubmit={submit}>
          <span className="eyebrow">Log in</span>
          <h1 style={{ marginTop: 18 }}>Back to the room.</h1>
          <p className="lede" style={{ fontSize: 16 }}>
            Your answers are waiting, and only you can see them.
          </p>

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
              autoComplete="current-password"
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
            <p className="small-print field-help">
              Eight characters or more. No password reset email yet.
            </p>
          </div>

          <button type="submit" className="btn btn-solid">
            Log in
          </button>
          <p className="auth-switch">
            No account yet? <Link href="/signup">Sign up</Link>
          </p>
        </form>

        <div className="auth-aside">
          <div className="auth-aside-card" data-reveal>
            <h2>
              Your room, <em>nobody else's.</em>
            </h2>
            <p className="lede">
              Everything in here is private to you, and one click deletes all of it.
            </p>
            <div className="aside-list">
              <div className="aside-item">
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                <span>Only you can see your answers and diagnoses.</span>
              </div>
              <div className="aside-item">
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                <span>One HttpOnly session cookie, and nothing else.</span>
              </div>
              <div className="aside-item">
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                <span>Your session records are saved for you, and only you.</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
