"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState, type MouseEvent, type ReactNode } from "react";
import { Wordmark } from "@/components/chrome";
import { ROOM_PHASE_EVENT } from "@/lib/debriefs";

const icon = (d: ReactNode) => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {d}
  </svg>
);

const items: { href: string; label: string; icon: ReactNode }[] = [
  {
    href: "/dashboard",
    label: "Dashboard",
    icon: icon(
      <>
        <rect x="3" y="3" width="7" height="9" rx="1.5" />
        <rect x="14" y="3" width="7" height="5" rx="1.5" />
        <rect x="14" y="12" width="7" height="9" rx="1.5" />
        <rect x="3" y="16" width="7" height="5" rx="1.5" />
      </>
    ),
  },
  {
    href: "/practice",
    label: "Practice interview",
    icon: icon(
      <>
        <rect x="9" y="3" width="6" height="11" rx="3" />
        <path d="M5 11a7 7 0 0 0 14 0" />
        <path d="M12 18v3" />
      </>
    ),
  },
  {
    href: "/history",
    label: "Past debriefs",
    icon: icon(
      <>
        <path d="M3 12a9 9 0 1 0 3-6.7" />
        <path d="M3 4v5h5" />
        <path d="M12 7v5l3 2" />
      </>
    ),
  },
];

const COLLAPSED_STORAGE_KEY = "unpause_sidebar_collapsed";

export default function StudioSidebar() {
  const pathname = usePathname();
  const [roomLive, setRoomLive] = useState(false);
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    try {
      setCollapsed(window.localStorage.getItem(COLLAPSED_STORAGE_KEY) === "1");
    } catch {}
  }, []);

  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(COLLAPSED_STORAGE_KEY, next ? "1" : "0");
      } catch {}
      return next;
    });
  };

  useEffect(() => {
    const onPhase = (e: Event) => setRoomLive((e as CustomEvent).detail === "live");
    window.addEventListener(ROOM_PHASE_EVENT, onPhase);
    return () => window.removeEventListener(ROOM_PHASE_EVENT, onPhase);
  }, []);

  // Leaving mid-interview would drop the session without a debrief, so ask first.
  const guard = (href: string) => (e: MouseEvent) => {
    if (!roomLive || href === pathname) return;
    if (!window.confirm("Leave the interview? It will end without saving a debrief. Use “End & debrief” to keep it.")) {
      e.preventDefault();
    }
  };

  return (
    <aside className={`studio-sidebar${collapsed ? " collapsed" : ""}`}>
      <div className="studio-sidebar-top">
        {!collapsed && (
          <Link href="/" className="studio-brand" aria-label="Unpause home" onClick={guard("/")}>
            <Wordmark />
          </Link>
        )}
        <button
          type="button"
          className="studio-collapse"
          onClick={toggleCollapsed}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!collapsed}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {icon(
            <>
              <rect x="3" y="4" width="18" height="16" rx="2" />
              <path d="M9 4v16" />
              {collapsed ? <path d="M13 10l2 2-2 2" /> : <path d="M16 10l-2 2 2 2" />}
            </>
          )}
        </button>
      </div>

      <nav className="studio-nav" aria-label="App">
        {items.map((item) => {
          const active = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`studio-nav-item${active ? " active" : ""}`}
              aria-current={active ? "page" : undefined}
              aria-label={collapsed ? item.label : undefined}
              title={collapsed ? item.label : undefined}
              onClick={guard(item.href)}
            >
              {item.icon}
              {!collapsed && <span>{item.label}</span>}
              {item.href === "/practice" && roomLive && <span className="studio-live-dot" aria-label="Interview live" />}
            </Link>
          );
        })}
      </nav>

      {!collapsed && (
        <div className="studio-sidebar-foot">
          <Link href="/how-it-works" className="studio-foot-link" onClick={guard("/how-it-works")}>
            How it works
          </Link>
          <Link href="/" className="studio-foot-link" onClick={guard("/")}>
            ← Back to site
          </Link>
        </div>
      )}
    </aside>
  );
}
