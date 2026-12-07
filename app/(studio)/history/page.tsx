"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import DebriefView from "@/components/debrief-view";
import DeliveryDetailsDrawer from "@/components/delivery-details-drawer";
import {
  deleteAllSessionsFromCloud,
  deleteSessionFromCloud,
  fetchCloudHistory,
  fmtDateLabel,
  isAuthConfigured,
  loadHistory,
  persistHistory,
  questionCount,
  syncLocalDebriefToCloud,
  type SavedDebrief,
} from "@/lib/debriefs";

export default function History() {
  const [items, setItems] = useState<SavedDebrief[] | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [signedIn, setSignedIn] = useState<boolean | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [localUnsynced, setLocalUnsynced] = useState<SavedDebrief[]>([]);
  const [syncingLocal, setSyncingLocal] = useState(false);
  const [syncError, setSyncError] = useState<string | null>(null);
  const [localBannerDismissed, setLocalBannerDismissed] = useState(false);
  const mountedRef = useRef(true);

  const loadSessions = useCallback(async () => {
    setLoadError(null);
    if (!isAuthConfigured()) {
      // Auth layer disabled: fall back to local history so the page still works.
      setSignedIn(false);
      setLocalUnsynced([]);
      const list = loadHistory();
      setItems(list);
      const wanted = new URLSearchParams(window.location.search).get("id");
      setSelectedId(list.find((d) => d.id === wanted)?.id ?? list[0]?.id ?? null);
      return;
    }

    const res = await fetchCloudHistory();
    if (!mountedRef.current) return;

    if (res.status === "unauthenticated" || res.status === "local_fallback") {
      setSignedIn(false);
      setLocalUnsynced([]);
      const list = loadHistory();
      setItems(list);
      const wanted = new URLSearchParams(window.location.search).get("id");
      setSelectedId(list.find((d) => d.id === wanted)?.id ?? list[0]?.id ?? null);
      return;
    }

    if (res.status === "error") {
      setLoadError(res.error);
      setItems(null);
      return;
    }

    setSignedIn(true);
    setItems(res.items);
    const wanted = new URLSearchParams(window.location.search).get("id");
    setSelectedId(res.items.find((d) => d.id === wanted)?.id ?? res.items[0]?.id ?? null);
    setLocalUnsynced(loadHistory());
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    setLocalBannerDismissed(false);
    void loadSessions();
    return () => {
      mountedRef.current = false;
    };
  }, [loadSessions]);

  const syncAllLocalToCloud = async () => {
    if (syncingLocal || localUnsynced.length === 0) return;
    setSyncingLocal(true);
    setSyncError(null);
    try {
      const remaining: SavedDebrief[] = [];
      let lastError: string | null = null;
      for (const entry of localUnsynced) {
        const res = await syncLocalDebriefToCloud(entry);
        if (!res.ok) {
          remaining.push(entry);
          lastError = res.error ?? "Could not sync one or more debriefs.";
        }
      }
      persistHistory(remaining);
      if (!mountedRef.current) return;
      setLocalUnsynced(remaining);
      if (remaining.length > 0 && lastError) {
        setSyncError(lastError);
      }
      await loadSessions();
    } finally {
      if (mountedRef.current) {
        setSyncingLocal(false);
      }
    }
  };

  const select = (id: string) => {
    setSelectedId(id);
    window.history.replaceState(null, "", `/history?id=${encodeURIComponent(id)}`);
  };

  const deleteOne = async (id: string) => {
    if (!window.confirm("Delete this saved debrief? This cannot be undone.")) return;
    if (signedIn) {
      const ok = await deleteSessionFromCloud(id);
      if (!ok) return;
    }
    const nextList = (items ?? []).filter((d) => d.id !== id);
    if (!signedIn) {
      persistHistory(nextList);
    }
    setItems(nextList);
    const nextSelected = selectedId === id ? (nextList[0]?.id ?? null) : selectedId;
    setSelectedId(nextSelected);
    window.history.replaceState(
      null,
      "",
      nextSelected ? `/history?id=${encodeURIComponent(nextSelected)}` : "/history"
    );
  };

  const clearAll = async () => {
    if (!window.confirm("Delete every saved debrief? This cannot be undone.")) return;
    if (signedIn) {
      const ok = await deleteAllSessionsFromCloud();
      if (!ok) return;
    }
    persistHistory([]);
    setLocalUnsynced([]);
    setItems([]);
    setSelectedId(null);
    window.history.replaceState(null, "", "/history");
  };

  const list = items ?? [];
  const selected = list.find((d) => d.id === selectedId) ?? null;

  return (
    <div className="dash">
      <header className="dash-head dash-head-row">
        <div>
          <h1 className="room-h1">
            How each one <em>landed.</em>
          </h1>
        </div>
        {list.length > 0 && (
          <button type="button" className="st-text-btn" onClick={clearAll}>
            Clear history
          </button>
        )}
      </header>

      {signedIn && localUnsynced.length > 0 && !localBannerDismissed && (
        <div className="small-print save-notice" role="status">
          <span>
            You have {localUnsynced.length} debrief{localUnsynced.length === 1 ? "" : "s"} saved
            only in this browser.
            {syncError ? ` ${syncError}` : ""}
          </span>{" "}
          <button
            type="button"
            className="st-text-btn"
            onClick={syncAllLocalToCloud}
            disabled={syncingLocal}
          >
            {syncingLocal ? "Syncing…" : "Sync to account"}
          </button>{" "}
          <button
            type="button"
            className="st-text-btn"
            onClick={() => setLocalBannerDismissed(true)}
            disabled={syncingLocal}
          >
            Dismiss
          </button>
        </div>
      )}

      {loadError ? (
        <section className="dash-start" role="alert">
          <div>
            <h2>Could not load your past debriefs</h2>
            <p>{loadError}</p>
          </div>
          <button type="button" className="btn btn-solid" onClick={() => void loadSessions()}>
            Try again
          </button>
        </section>
      ) : items !== null && list.length === 0 ? (
        <section className="dash-start">
          <div>
            <h2>No debriefs yet</h2>
            <p>Finish a practice interview and its written debrief is saved here so you can review it anytime.</p>
          </div>
          <Link href="/practice" className="btn btn-solid">
            Start an interview
          </Link>
        </section>
      ) : (
        <div className="hist">
          <ul className="hist-list" aria-label="Saved sessions">
            {list.map((d) => {
              const score = d.summary.audio?.session_score?.overall_score_0_100;
              const active = d.id === selectedId;
              return (
                <li key={d.id}>
                  <button
                    type="button"
                    className={`hist-item${active ? " active" : ""}`}
                    aria-current={active ? "true" : undefined}
                    onClick={() => select(d.id)}
                  >
                    <span>
                      <strong>{d.role}</strong>
                      <small>
                        {fmtDateLabel(d.createdAt)} · {questionCount(d)} q
                      </small>
                    </span>
                    <em>{typeof score === "number" ? Math.round(score) : "—"}</em>
                  </button>
                </li>
              );
            })}
          </ul>

          <div className="hist-detail">
            {selected && (
              <>
                <div className="st-turn-bar">
                  <span className="room-clock">
                    {selected.role} · {fmtDateLabel(selected.createdAt)}
                  </span>
                  <div className="st-turn-links">
                    <button
                      type="button"
                      className="st-text-btn"
                      onClick={() => deleteOne(selected.id)}
                    >
                      Delete
                    </button>
                    <button
                      type="button"
                      className="dd-trigger"
                      onClick={() => setDetailsOpen(true)}
                      aria-label="Open delivery details"
                    >
                      <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
                        <path d="M2 12V8M6 12V4M10 12V6M14 12V2" />
                      </svg>
                      <span>Details</span>
                    </button>
                  </div>
                </div>
                <DebriefView summary={selected.summary} />
              </>
            )}
          </div>
        </div>
      )}

      <DeliveryDetailsDrawer
        open={detailsOpen && !!selected}
        onClose={() => setDetailsOpen(false)}
        mode="debrief"
        subtitle={selected ? `${selected.role} · ${fmtDateLabel(selected.createdAt)}` : undefined}
        details={selected?.summary.audio?.details}
        sessionScore={selected?.summary.audio?.session_score}
        latestMetrics={selected?.summary.audio?.latest_metrics ?? null}
        camera={
          selected?.summary.review
            ? {
                enabled: true,
                eye_contact_pct: selected.summary.review.stats.eye_contact_pct,
                composed_pct: selected.summary.review.stats.composed_pct,
              }
            : null
        }
      />
    </div>
  );
}
