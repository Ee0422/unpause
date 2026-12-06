"use client";

import { useEffect, useState } from "react";
import type { FeedbackIssue, SessionSummary } from "@/lib/debriefs";
import { openMetricsGuide } from "@/lib/metrics-guide";
import { isQuestionBookmarked, toggleQuestionBookmark } from "@/lib/questions";

function normKey(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

/**
 * Mistakes shown as: what you said -> bold problem takeaway + bullets -> expandable solution bullets.
 * Used for per-answer feedback in the room and per-question feedback in the debrief.
 */
export function FeedbackIssues({ issues }: { issues: FeedbackIssue[] }) {
  return (
    <ol className="fx-list">
      {issues.map((issue, i) => {
        const rawProblemPoints = (issue.problem_points ?? [])
          .map((s) => s.trim())
          .filter(Boolean);
        const rawProblem = (issue.problem || "").trim();

        let headline = "";
        let detailPoints: string[] = [];
        if (
          rawProblem &&
          rawProblemPoints.length > 1 &&
          normKey(rawProblem) === normKey(rawProblemPoints.join(" "))
        ) {
          headline = rawProblemPoints[0];
          detailPoints = rawProblemPoints.slice(1);
        } else {
          headline = rawProblem || rawProblemPoints[0] || "";
          const headKey = normKey(headline);
          detailPoints = rawProblemPoints.filter((pt) => normKey(pt) !== headKey);
        }

        const solutionPoints =
          issue.solution_points && issue.solution_points.length > 0
            ? issue.solution_points.filter(Boolean)
            : issue.fix
              ? [issue.fix]
              : [];

        return (
          <li key={i} className="fx-item">
            {issue.quote && (
              <p className="fx-quote">
                <span className="fx-label">You said</span>
                <q>{issue.quote}</q>
              </p>
            )}
            {headline && <p className="fx-problem">{headline}</p>}
            {detailPoints.length > 0 && (
              <ul className="fx-points">
                {detailPoints.map((pt, j) => (
                  <li key={j}>{pt}</li>
                ))}
              </ul>
            )}
            {solutionPoints.length > 0 && (
              <details className="fx-solution">
                <summary className="fx-solution-sum">
                  <span className="fx-label fx-label-fix">Solution</span>
                  <span className="fx-chevron" aria-hidden="true" />
                </summary>
                <ul className="fx-points fx-points-sol">
                  {solutionPoints.map((pt, j) => (
                    <li key={j}>{pt}</li>
                  ))}
                </ul>
              </details>
            )}
          </li>
        );
      })}
    </ol>
  );
}

/** The written debrief for one finished session. Used by the practice room and Past debriefs. */
export default function DebriefView({
  summary,
  fallbackTranscript = "",
}: {
  summary: SessionSummary | null;
  fallbackTranscript?: string;
}) {
  const finalScore = summary?.audio?.session_score;
  const finalDebrief = summary?.debrief;
  const finalVideo = summary?.review;
  const finalTranscript = summary?.audio?.transcript_text || fallbackTranscript;
  const eyeContact = finalVideo?.stats?.eye_contact_pct;
  const [bookmarked, setBookmarked] = useState<Record<string, boolean>>({});

  useEffect(() => {
    const next: Record<string, boolean> = {};
    for (const item of finalDebrief?.per_question ?? []) {
      if (item.question) {
        next[item.question] = isQuestionBookmarked(item.question);
      }
    }
    setBookmarked(next);
  }, [finalDebrief]);

  return (
    <>
      <div className="vc-review" style={{ marginTop: 16 }}>
        <p className="vc-review-lead">
          {finalDebrief?.overall_impression || finalVideo?.overall_impression || "Session finished."}
        </p>

        {(finalScore || (eyeContact !== null && eyeContact !== undefined)) && (
          <div className="st-metric-strip-wrap">
            <div className="st-metric-strip">
              {finalScore && (
                <>
                  <div>
                    <span>Fluency</span>
                    <strong>{Math.round(finalScore.fluency_score_0_100)}/100</strong>
                  </div>
                  <div>
                    <span>Pace</span>
                    <strong>{Math.round(finalScore.pace_score_0_100)}/100</strong>
                  </div>
                  <div>
                    <span>Clarity</span>
                    <strong>{Math.round(finalScore.clarity_score_0_100)}/100</strong>
                  </div>
                </>
              )}
              {eyeContact !== null && eyeContact !== undefined && (
                <div>
                  <span>Eye contact</span>
                  <strong>{eyeContact}%</strong>
                </div>
              )}
            </div>
            <button
              type="button"
              className="st-text-btn mg-inline-link"
              onClick={() => openMetricsGuide()}
            >
              What these mean
            </button>
          </div>
        )}

        {(finalDebrief?.priorities?.length ?? 0) > 0 && (
          <div className="vc-review-block">
            <div className="vc-review-label">Fix these next time</div>
            <ol className="fx-priorities">
              {finalDebrief!.priorities.map((p, i) => (
                <li key={i}>{p}</li>
              ))}
            </ol>
          </div>
        )}
      </div>

      {(finalDebrief?.per_question?.length ?? 0) > 0 && (
        <div className="st-pq-section">
          {finalDebrief!.per_question.map((item, idx) => {
            const isSaved = Boolean(bookmarked[item.question]);
            return (
              <div key={idx} className="vc-review" style={{ marginTop: 14 }}>
                <div className="vc-summary-head">
                  <span>Question {idx + 1}</span>
                  <div className="vc-summary-actions">
                    <span className="small-print">{item.tags.join(" · ")}</span>
                    {item.question && (
                      <button
                        type="button"
                        className={`qb-star qb-star-sm${isSaved ? " active" : ""}`}
                        onClick={() => {
                          toggleQuestionBookmark(item.question);
                          setBookmarked((prev) => ({
                            ...prev,
                            [item.question]: isQuestionBookmarked(item.question),
                          }));
                        }}
                        aria-pressed={isSaved}
                      >
                        {isSaved ? "★ Saved" : "☆ Save to retry"}
                      </button>
                    )}
                  </div>
                </div>
              <p className="st-pq-title">{item.question}</p>

              {item.issues && item.issues.length > 0 ? (
                <FeedbackIssues issues={item.issues} />
              ) : (
                // Debriefs saved before quote-anchored feedback existed.
                <FeedbackIssues issues={[{ quote: "", problem: item.what_was_missing, fix: "" }]} />
              )}

              {item.stronger_rewrite && (
                <details className="st-rewrite-box st-rewrite-toggle">
                  <summary className="st-rewrite-sum">
                    <span className="st-rewrite-label">How a stronger answer sounds</span>
                    <span className="fx-chevron" aria-hidden="true" />
                  </summary>
                  <p>{item.stronger_rewrite}</p>
                </details>
              )}
              </div>
            );
          })}
        </div>
      )}

      {finalVideo && (finalVideo.first_impression || finalVideo.timeline_moments.length > 0) && (
        <div className="vc-review" style={{ marginTop: 14 }}>
          <div className="vc-summary-head">
            <span>Camera &amp; presence</span>
            <span className="small-print">
              {finalVideo.stats.composed_pct !== null ? `Composed ${finalVideo.stats.composed_pct}%` : ""}
            </span>
          </div>
          {finalVideo.first_impression && (
            <p className="vc-review-text" style={{ marginBottom: 10 }}>
              <strong>{finalVideo.first_impression.headline}.</strong> {finalVideo.first_impression.note}
            </p>
          )}
          {finalVideo.timeline_moments.length > 0 && (
            <div className="vc-timeline">
              {finalVideo.timeline_moments.slice(0, 4).map((m, idx) => (
                <div key={idx} className="vc-moment">
                  <div className="vc-moment-meta">
                    <span className={`vc-moment-dot ${m.kind === "strength" ? "ok" : "warn"}`} />
                    <span className="vc-moment-time">{m.time_label}</span>
                    <span className="vc-moment-seg">{m.segment}</span>
                  </div>
                  <div className="vc-moment-body">
                    <strong>{m.headline}</strong>
                    <p>{m.note}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {finalTranscript && (
        <details className="ac-transcript-box">
          <summary>Read full transcript</summary>
          <p>{finalTranscript}</p>
        </details>
      )}
    </>
  );
}
