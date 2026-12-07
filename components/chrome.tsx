"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { useScrollChrome, useMobileCta } from "@/lib/reveal";
import { isStudioPath } from "@/lib/studio";
import { createClient } from "@/lib/supabase/client";

const navLinks = [
  { href: "/how-it-works", label: "How it works" },
  { href: "/pricing", label: "Pricing" },
  { href: "/about", label: "About" },
  { href: "/privacy", label: "Privacy" },
];

type SessionUser = { email?: string; name?: string; avatar?: string | null };

/** Reads the Supabase session on mount; null when unconfigured or signed out. */
function useSessionUser(): SessionUser | null {
  const [user, setUser] = useState<SessionUser | null>(null);

  useEffect(() => {
    const configured =
      process.env.NEXT_PUBLIC_SUPABASE_URL && process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY;
    if (!configured) return;
    const supabase = createClient();
    supabase.auth.getUser().then(({ data }) => {
      const u = data.user;
      if (u) {
        setUser({
          email: u.email,
          name:
            (u.user_metadata?.full_name as string | undefined) ??
            (u.user_metadata?.name as string | undefined) ??
            u.email?.split("@")[0],
          avatar: (u.user_metadata?.avatar_url as string | undefined) ?? null,
        });
      }
    });
  }, []);

  return user;
}

export function Wordmark({ light = false }: { light?: boolean }) {
  return (
    <span className="wordmark" style={light ? { color: "var(--paper)" } : undefined}>
      <span className="wordmark-bars" aria-hidden="true">
        <span className="wordmark-bar" style={light ? { background: "var(--paper)" } : undefined} />
        <span className="wordmark-bar clay" />
      </span>
      npause
    </span>
  );
}

export function SiteHeader() {
  const progressRef = useRef<HTMLDivElement>(null);
  const hidden = useScrollChrome(progressRef);
  const showMobileCta = useMobileCta();
  const pathname = usePathname();
  const user = useSessionUser();
  // The app area (dashboard, practice, debriefs) has its own sidebar instead.
  if (isStudioPath(pathname)) return null;

  return (
    <>
      <div className="progress-bar" ref={progressRef} aria-hidden="true" />
      <header className={`site-header${hidden ? " hidden" : ""}`}>
        <div className="container header-inner">
          <Link href="/" aria-label="Unpause home">
            <Wordmark />
          </Link>
          <nav className="header-nav" aria-label="Main">
            {navLinks.map((l) => (
              <Link key={l.href} href={l.href}>
                {l.label}
              </Link>
            ))}
          </nav>
          <div className="header-actions">
            {user ? (
              <>
                <Link
                  href="/dashboard"
                  className="header-user"
                  title={user.email ? `${user.email} · Open dashboard` : "Open dashboard"}
                >
                  {user.avatar ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={user.avatar} alt="" className="header-avatar" />
                  ) : (
                    <span className="header-avatar header-avatar-fallback">
                      {(user.name ?? "U").slice(0, 1).toUpperCase()}
                    </span>
                  )}
                  <span className="header-user-name">{user.name ?? user.email}</span>
                </Link>
                <Link href="/practice" className="btn btn-solid">
                  Practice
                </Link>
                <form action="/auth/signout" method="post">
                  <button type="submit" className="btn btn-ghost">
                    Log out
                  </button>
                </form>
              </>
            ) : (
              <>
                <Link href="/login" className="btn btn-ghost">
                  Log in
                </Link>
                <Link href="/dashboard" className="btn btn-solid">
                  Start practising
                </Link>
              </>
            )}
          </div>
        </div>
      </header>
      <Link href="/dashboard" className={`mobile-cta${showMobileCta ? " in" : ""}`} aria-hidden={!showMobileCta}>
        <span>Start practising — free</span>
        <span aria-hidden="true">→</span>
      </Link>
    </>
  );
}

export function SiteFooter() {
  return (
    <footer className="footer">
      <div className="container">
        <div className="footer-top">
          <div>
            <Link href="/" aria-label="Unpause home">
              <Wordmark />
            </Link>
            <p className="small-print" style={{ marginTop: 14 }}>
              Turn every pause into progress.
            </p>
          </div>
          <nav className="footer-links" aria-label="Footer">
            <Link href="/how-it-works">How it works</Link>
            <Link href="/pricing">Pricing</Link>
            <Link href="/about">About</Link>
            <Link href="/about#credits">Credits</Link>
            <Link href="/privacy">Privacy</Link>
          </nav>
        </div>
        <p className="footer-note">
          Built for the YTL AI Lab Hackathon. Released under PolyForm Noncommercial 1.0.0 — a
          self-practice tool for candidates, not for screening or evaluating other people.
        </p>
      </div>
    </footer>
  );
}
