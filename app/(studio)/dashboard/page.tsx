"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { fmtDateLabel, isAuthConfigured, loadHistory, loadHistoryFromCloud, questionCount, type SavedDebrief } from "@/lib/debriefs";
import { openMetricsGuide } from "@/lib/metrics-guide";

function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function shortDate(iso: string) {
  try {
    return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  } catch {
    return "";
  }
}

const SKILLS = [
  { key: "fluency_score_0_100", label: "Fluency", hint: "Fillers and long pauses" },
  { key: "pace_score_0_100", label: "Pace", hint: "Not rushing, not dragging" },
  { key: "steadiness_score_0_100", label: "Steadiness", hint: "Voice holds up to the end" },
  { key: "clarity_score_0_100", label: "Clarity", hint: "Easy to follow out loud" },
] as const;

export default function Dashboard() {
  const [history, setHistory] = useState<SavedDebrief[] | null>(null);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    if (!isAuthConfigured()) {
      setHistory(loadHistory());
      return;
    }
    let cancelled = false;
    (async () => {
      const res = await fetch("/api/sessions", { cache: "no-store" });
      if (res.status === 401) {
        if (!cancelled) setHistory([]);
        return;
      }
      const data = await res.json();
      if (cancelled) return;
      const sessions = Array.isArray(data?.sessions) ? data.sessions : [];
      setHistory(
        sessions.map((s: any) => ({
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
        }))
      );
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const items = history ?? [];
  const scored = items.filter((d) => d.summary.audio?.session_score);
  const overallAvg = mean(scored.map((d) => d.summary.audio!.session_score!.overall_score_0_100));
  const eyeVals = items
    .map((d) => d.summary.review?.stats?.eye_contact_pct)
    .filter((v): v is number => typeof v === "number");
  const eyeAvg = mean(eyeVals);
  const questions = items.reduce((n, d) => n + questionCount(d), 0);
  const latest = items[0];

  // Oldest → newest so the trend reads left to right.
  const trend = [...scored].reverse().map((d) => ({
    id: d.id,
    date: d.createdAt,
    role: d.role,
    score: Math.round(d.summary.audio!.session_score!.overall_score_0_100),
  }));

  const skillAvgs = SKILLS.map((s) => ({
    ...s,
    value: mean(scored.map((d) => d.summary.audio!.session_score![s.key])),
  }));

  const focus = latest?.summary.debrief?.priorities?.slice(0, 3) ?? [];

  return (
    <div className="dash">
      <header className="dash-head">
        <h1 className="room-h1">
          {items.length === 0 ? (
            <>
              Ready for your <em>first</em> interview?
            </>
          ) : (
            <>
              Welcome <em>back.</em>
            </>
          )}
        </h1>
      </header>

      <section className="dash-start">
        <div>
          <h2>Practice interview</h2>
          <p>
            Three questions, about 10 minutes. The interviewer asks out loud, you answer when it&apos;s your
            turn, and you get feedback after each answer plus a full debrief at the end.
          </p>
        </div>
        <Link href="/practice" className="btn btn-solid">
          {items.length === 0 ? "Start your first interview" : "Start a new interview"}
        </Link>
      </section>

      <section className="dash-tiles" aria-label="Your numbers">
        <div className="dash-tile">
          <span>Sessions</span>
          <strong>{history === null ? "…" : items.length}</strong>
          <small>{latest ? `Last: ${fmtDateLabel(latest.createdAt)}` : "None yet"}</small>
        </div>
        <div className="dash-tile">
          <span>Questions answered</span>
          <strong>{history === null ? "…" : questions}</strong>
          <small>Across saved sessions</small>
        </div>
        <div className="dash-tile">
          <span>Average delivery</span>
          <strong>
            {overallAvg === null ? "—" : Math.round(overallAvg)}
            {overallAvg !== null && <em>/100</em>}
          </strong>
          <small>{scored.length > 0 ? `From ${scored.length} scored session${scored.length === 1 ? "" : "s"}` : "Needs one session"}</small>
        </div>
        <div className="dash-tile">
          <span>Eye contact</span>
          <strong>
            {eyeAvg === null ? "—" : Math.round(eyeAvg)}
            {eyeAvg !== null && <em>%</em>}
          </strong>
          <small>{eyeVals.length > 0 ? "Average with camera on" : "Turn the camera on to track"}</small>
        </div>
      </section>

      <div className="dash-grid">
        <section className="dash-card">
          <div className="dash-card-head">
            <h3>Delivery score by session</h3>
            <span className="small-print">0–100, oldest to newest</span>
          </div>
          {trend.length === 0 ? (
            <p className="dash-empty">Finish an interview and your score will show up here.</p>
          ) : (
            <div className="dash-chart" onMouseLeave={() => setHover(null)}>
              <div className="dash-chart-grid" aria-hidden="true">
                <span data-v="100" />
                <span data-v="50" />
                <span data-v="0" />
              </div>
              <div className="dash-bars">
                {trend.map((t, i) => (
                  <button
                    key={t.id}
                    type="button"
                    className={`dash-bar-hit${hover === i ? " hover" : ""}`}
                    onMouseEnter={() => setHover(i)}
                    onFocus={() => setHover(i)}
                    onBlur={() => setHover(null)}
                    aria-label={`${fmtDateLabel(t.date)}, ${t.role}: ${t.score} out of 100`}
                  >
                    <span className="dash-bar" style={{ height: `${Math.max(2, t.score)}%` }} />
                    {i === trend.length - 1 && (
                      <span className="dash-bar-label" style={{ bottom: `calc(${Math.max(2, t.score)}% + 4px)` }}>
                        {t.score}
                      </span>
                    )}
                    <span className="dash-bar-x">{shortDate(t.date)}</span>
                    {hover === i && (
                      <span className="dash-tip" role="tooltip">
                        <strong>{t.score}/100</strong>
                        <span>{t.role}</span>
                        <span>{fmtDateLabel(t.date)}</span>
                      </span>
                    )}
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>

        <section className="dash-card">
          <div className="dash-card-head">
            <h3>Skills</h3>
            <button
              type="button"
              className="st-text-btn"
              onClick={() => openMetricsGuide()}
            >
              What these mean
            </button>
          </div>
          <div className="dash-skills">
            {skillAvgs.map((s) => (
              <div key={s.key} className="dash-skill">
                <div className="dash-skill-top">
                  <span>{s.label}</span>
                  <strong>{s.value === null ? "—" : Math.round(s.value)}</strong>
                </div>
                <div
                  className="dash-meter"
                  role="meter"
                  aria-label={s.label}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={s.value === null ? undefined : Math.round(s.value)}
                >
                  <span style={{ width: `${s.value === null ? 0 : Math.round(s.value)}%` }} />
                </div>
                <small>{s.hint}</small>
              </div>
            ))}
          </div>
        </section>

        <section className="dash-card">
          <div className="dash-card-head">
            <h3>Fix these next time</h3>
            <span className="small-print">From your last debrief</span>
          </div>
          {focus.length === 0 ? (
            <p className="dash-empty">Your debrief will list the exact habits to fix, with examples.</p>
          ) : (
            <ol className="dash-focus">
              {focus.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ol>
          )}
        </section>

        <section className="dash-card">
          <div className="dash-card-head">
            <h3>Recent sessions</h3>
            {items.length > 0 && (
              <Link href="/history" className="st-text-btn">
                See all
              </Link>
            )}
          </div>
          {items.length === 0 ? (
            <p className="dash-empty">No sessions yet.</p>
          ) : (
            <ul className="dash-recent">
              {items.slice(0, 4).map((d) => {
                const score = d.summary.audio?.session_score?.overall_score_0_100;
                return (
                  <li key={d.id}>
                    <Link href={`/history?id=${encodeURIComponent(d.id)}`}>
                      <span>
                        <strong>{d.role}</strong>
                        <small>
                          {fmtDateLabel(d.createdAt)} · {questionCount(d)} question{questionCount(d) === 1 ? "" : "s"}
                        </small>
                      </span>
                      <em>{typeof score === "number" ? Math.round(score) : "—"}</em>
                    </Link>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
