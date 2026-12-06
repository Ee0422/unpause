"use client";

import type { FeedbackIssue, SessionSummary } from "@/lib/debriefs";

/**
 * Mistakes shown as: what you said → what went wrong → what to do instead.
 * Used for per-answer feedback in the room and per-question feedback in the debrief.
 */
export function FeedbackIssues({ issues }: { issues: FeedbackIssue[] }) {
  return (
    <ol className="fx-list">
      {issues.map((issue, i) => (
        <li key={i} className="fx-item">
          {issue.quote && (
            <p className="fx-quote">
              <span className="fx-label">You said</span>
              <q>{issue.quote}</q>
            </p>
          )}
          {issue.problem && <p className="fx-problem">{issue.problem}</p>}
          {issue.fix && (
            <p className="fx-fix">
              <span className="fx-label fx-label-fix">Instead</span>
              {issue.fix}
            </p>
          )}
        </li>
      ))}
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

  return (
    <>
      <div className="vc-review" style={{ marginTop: 16 }}>
        <p className="vc-review-lead">
          {finalDebrief?.overall_impression || finalVideo?.overall_impression || "Session finished."}
        </p>

        {(finalScore || (eyeContact !== null && eyeContact !== undefined)) && (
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
          {finalDebrief!.per_question.map((item, idx) => (
            <div key={idx} className="vc-review" style={{ marginTop: 14 }}>
              <div className="vc-summary-head">
                <span>Question {idx + 1}</span>
                <span className="small-print">{item.tags.join(" · ")}</span>
              </div>
              <p className="st-pq-title">{item.question}</p>

              {item.issues && item.issues.length > 0 ? (
                <FeedbackIssues issues={item.issues} />
              ) : (
                // Debriefs saved before quote-anchored feedback existed.
                <FeedbackIssues issues={[{ quote: "", problem: item.what_was_missing, fix: "" }]} />
              )}

              {item.stronger_rewrite && (
                <div className="st-rewrite-box">
                  <div className="st-rewrite-label">How a stronger answer sounds</div>
                  <p>{item.stronger_rewrite}</p>
                </div>
              )}
            </div>
          ))}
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
