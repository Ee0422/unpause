"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import DebriefView from "@/components/debrief-view";
import { fmtDateLabel, loadHistory, persistHistory, questionCount, type SavedDebrief } from "@/lib/debriefs";

export default function History() {
  const [items, setItems] = useState<SavedDebrief[] | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    const list = loadHistory();
    setItems(list);
    const wanted = new URLSearchParams(window.location.search).get("id");
    setSelectedId(list.find((d) => d.id === wanted)?.id ?? list[0]?.id ?? null);
  }, []);

  const select = (id: string) => {
    setSelectedId(id);
    window.history.replaceState(null, "", `/history?id=${encodeURIComponent(id)}`);
  };

  const clearAll = () => {
    if (!window.confirm("Delete all saved debriefs from this browser?")) return;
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
          <span className="eyebrow">Past debriefs</span>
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
                </div>
                <DebriefView summary={selected.summary} />
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
