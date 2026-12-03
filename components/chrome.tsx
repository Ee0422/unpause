"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useRef } from "react";
import { useScrollChrome, useMobileCta } from "@/lib/reveal";

const navLinks = [
  { href: "/how-it-works", label: "How it works" },
  { href: "/pricing", label: "Pricing" },
  { href: "/about", label: "About" },
  { href: "/privacy", label: "Privacy" },
];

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
  const isRoom = pathname === "/practice";

  if (isRoom) {
    return (
      <header className="site-header" style={{ transform: "none" }}>
        <div className="container header-inner">
          <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
            <Link href="/" aria-label="Unpause home">
              <Wordmark />
            </Link>
            <span style={{ fontWeight: 600, fontSize: 15, color: "var(--muted)" }}>Practice</span>
          </div>
          <div className="header-actions">
            <Link href="/" className="btn btn-solid">
              End session
            </Link>
          </div>
        </div>
      </header>
    );
  }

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
            <Link href="/login" className="btn btn-ghost">
              Log in
            </Link>
            <Link href="/signup" className="btn btn-solid">
              Sign up
            </Link>
          </div>
        </div>
      </header>
      <Link href="/signup" className={`mobile-cta${showMobileCta ? " in" : ""}`} aria-hidden={!showMobileCta}>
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
            <Link href="/privacy">Privacy</Link>
          </nav>
        </div>
        <p className="footer-note">
          Built for the YTL AI Lab Hackathon. Unpause is a self-practice tool for candidates — not
          for screening or evaluating other people.
        </p>
      </div>
    </footer>
  );
}
