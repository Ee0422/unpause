"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useState } from "react";
import { GoogleButton } from "@/components/google-auth";

export default function Signup() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const first = name.trim().split(/\s+/)[0] || "there";
    router.push(`/thanks?name=${encodeURIComponent(first)}`);
  };

  return (
    <div className="container">
      <div className="auth-single">
        <form className="auth-card" onSubmit={submit}>
          <h1>Create your room.</h1>
          <p className="lede" style={{ fontSize: 16 }}>
            Free in full. No card.
          </p>

          <Suspense fallback={null}>
            <GoogleButton label="Sign up with Google" />
          </Suspense>
          <div className="auth-divider" role="separator">
            <span>or create an account with email</span>
          </div>

          <div className="field">
            <label htmlFor="name">First name</label>
            <input
              id="name"
              name="name"
              type="text"
              autoComplete="given-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
            />
          </div>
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
              autoComplete="new-password"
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
            Create account — free
          </button>
          <p className="auth-switch">
            Already have a room? <Link href="/login">Log in</Link>
          </p>
        </form>
      </div>
    </div>
  );
}
