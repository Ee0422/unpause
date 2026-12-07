"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { Suspense, useState } from "react";
import { AuthDivider, GoogleButton } from "@/components/google-auth";
import { EmailPasswordForm } from "@/components/email-auth";

export default function Login() {
  const router = useRouter();

  return (
    <div className="container">
      <div className="auth-grid">
        <div className="auth-card">
          <h1>Back to the room.</h1>
          <p className="lede" style={{ fontSize: 16 }}>
            Your answers are waiting, and only you can see them.
          </p>

          <Suspense fallback={null}>
            <GoogleButton label="Continue with Google" />
          </Suspense>
          <AuthDivider />

          <Suspense fallback={null}>
            <EmailPasswordForm
              mode="login"
              submitLabel="Log in"
              onSuccess={() => router.push("/dashboard")}
            />
          </Suspense>

          <p className="auth-switch">
            No account yet? <Link href="/signup">Sign up</Link>
          </p>
        </div>

        <div className="auth-aside">
          <div className="auth-aside-card" data-reveal>
            <h2>
              Your room, <em>nobody else's.</em>
            </h2>
            <p className="lede">
              Everything in here is private to you, and you can delete your saved debriefs anytime.
            </p>
            <div className="aside-list">
              <div className="aside-item">
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                <span>Only you can see your answers and debriefs.</span>
              </div>
              <div className="aside-item">
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                <span>Private to your account — no ad trackers or sharing.</span>
              </div>
              <div className="aside-item">
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                <span>Your voice and video are never recorded or stored.</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
