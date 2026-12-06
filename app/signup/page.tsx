"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useState } from "react";
import { GoogleButton } from "@/components/google-auth";
import { EmailPasswordForm } from "@/components/email-auth";

export default function Signup() {
  const router = useRouter();
  const [name, setName] = useState("");

  return (
    <div className="container">
      <div className="auth-single">
        <div className="auth-card">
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

          <Suspense fallback={null}>
            <EmailPasswordForm
              mode="signup"
              submitLabel="Create account — free"
              onSuccess={() => {
                const first = name.trim().split(/\s+/)[0] || "there";
                router.push(`/thanks?name=${encodeURIComponent(first)}`);
              }}
            />
          </Suspense>

          <p className="auth-switch">
            Already have a room? <Link href="/login">Log in</Link>
          </p>
        </div>
      </div>
    </div>
  );
}
