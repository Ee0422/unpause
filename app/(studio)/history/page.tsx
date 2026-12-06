"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import DebriefView from "@/components/debrief-view";
import DeliveryDetailsDrawer from "@/components/delivery-details-drawer";
import {
  deleteAllSessionsFromCloud,
  deleteSessionFromCloud,
  fmtDateLabel,
  isAuthConfigured,
  loadHistory,
  loadHistoryFromCloud,
  persistHistory,
  questionCount,
  type SavedDebrief,
} from "@/lib/debriefs";

export default function History() {
  const [items, setItems] = useState<SavedDebrief[] | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [signedIn, setSignedIn] = useState<boolean | null>(null);

  useEffect(() => {
    if (!isAuthConfigured()) {
      // Auth layer disabled: fall back to local history so the page still works.
      setSignedIn(false);
      const list = loadHistory();
      setItems(list);
      const wanted = new URLSearchParams(window.location.search).get("id");
      setSelectedId(list.find((d) => d.id === wanted)?.id ?? list[0]?.id ?? null);
      return;
    }
    let cancelled = false;
    (async () => {
      const res = await fetch("/api/sessions", { cache: "no-store" });
      if (res.status === 401) {
        if (!cancelled) {
          setSignedIn(false);
          setItems([]);
        }
        return;
      }
      const data = await res.json();
      if (cancelled) return;
      setSignedIn(true);
      const sessions = Array.isArray(data?.sessions) ? data.sessions : [];
      const list: SavedDebrief[] = sessions.map((s: any) => ({
        id: String(s.id),
        createdAt: String(s.created_at),
        role: String(s.role ?? "Practice interview"),
        summary: {
          debrief: s.debriefs
            ? {
                overall_impression: s.debriefs.overall_impression ?? "",
                strengths: s.debriefs.strengths ?? [],
                priorities: s.debriefs.priorities ?? [],
                per_question: (s.interview_turns ?? []).map((t: any) => ({
                  question: t.question,
                  answer_text: t.answer_text ?? "",
                  followup_question: t.followup_question ?? undefined,
                  followup_answer: t.followup_answer ?? undefined,
                  followups: t.followups ?? [],
                  tags: t.tags ?? [],
                  delivery: t.delivery ?? undefined,
                  feedback: t.feedback ?? undefined,
                })),
              }
            : null,
          audio: {
            session_score: s.debriefs?.scores ?? null,
            latest_metrics: s.debriefs?.metrics ?? null,
            transcript_text: s.debriefs?.transcript_text ?? null,
          },
          review: s.debriefs?.video_review ?? null,
        },
      }));
      setItems(list);
      const wanted = new URLSearchParams(window.location.search).get("id");
      setSelectedId(list.find((d) => d.id === wanted)?.id ?? list[0]?.id ?? null);
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const select = (id: string) => {
    setSelectedId(id);
    window.history.replaceState(null, "", `/history?id=${encodeURIComponent(id)}`);
  };

  const clearAll = async () => {
    if (!window.confirm("Delete every saved debrief? This cannot be undone.")) return;
    if (signedIn) {
      const ok = await deleteAllSessionsFromCloud();
      if (!ok) return;
    }
    persistHistory([]);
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

      {items !== null && list.length === 0 ? (
        <section className="dash-start">
          <div>
            <h2>No debriefs yet</h2>
            <p>Finish a practice interview and its written debrief is saved here, in this browser.</p>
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
