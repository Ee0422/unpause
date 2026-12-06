"use client";

import { useEffect } from "react";
import type {
  AudioDeliveryDetails,
  LiveCameraStats,
  LiveMetricsSnapshot,
  SessionScore,
} from "@/lib/debriefs";
import { openMetricsGuide } from "@/lib/metrics-guide";

interface DeliveryDetailsDrawerProps {
  open: boolean;
  onClose: () => void;
  mode: "live" | "debrief";
  subtitle?: string;
  details?: AudioDeliveryDetails | null;
  sessionScore?: SessionScore | null;
  latestMetrics?: LiveMetricsSnapshot | null;
  camera?: LiveCameraStats | null;
}

function fmtTimestamp(ms: number): string {
  const totalSec = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function fmtSeconds(ms: number): string {
  if (!ms || ms <= 0) return "0.0s";
  return `${(ms / 1000).toFixed(1)}s`;
}

export default function DeliveryDetailsDrawer({
  open,
  onClose,
  mode,
  subtitle,
  details,
  sessionScore,
  latestMetrics,
  camera,
}: DeliveryDetailsDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const telemetry = details?.telemetry ?? [];
  const activeWpmPts = telemetry.filter((pt) => pt.has_sufficient_speech && pt.wpm > 0);
  const latestActivePt = activeWpmPts.length > 0 ? activeWpmPts[activeWpmPts.length - 1] : null;
  const currentWpm =
    mode === "live" && latestMetrics?.has_sufficient_speech && latestMetrics?.pace?.wpm && latestMetrics.pace.wpm > 0
      ? Math.round(latestMetrics.pace.wpm)
      : latestActivePt
        ? Math.round(latestActivePt.wpm)
        : null;
  const avgWpm = details?.avg_wpm !== null && details?.avg_wpm !== undefined ? Math.round(details.avg_wpm) : null;

  // SVG WPM chart geometry
  const W = 360;
  const H = 140;
  const PAD_L = 34;
  const PAD_R = 12;
  const PAD_T = 14;
  const PAD_B = 24;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const wpmValues = activeWpmPts.map((p) => p.wpm);
  const yMin = Math.max(60, Math.min(100, ...(wpmValues.length ? wpmValues.map((v) => Math.floor((v - 15) / 10) * 10) : [90])));
  const yMax = Math.min(260, Math.max(190, ...(wpmValues.length ? wpmValues.map((v) => Math.ceil((v + 15) / 10) * 10) : [200])));
  const ySpan = Math.max(1, yMax - yMin);

  const minT = activeWpmPts.length ? activeWpmPts[0].t_ms : 0;
  const maxT = activeWpmPts.length ? activeWpmPts[activeWpmPts.length - 1].t_ms : 1;
  const tSpan = Math.max(1, maxT - minT);

  const toX = (t: number) => PAD_L + ((t - minT) / tSpan) * plotW;
  const toY = (wpm: number) => PAD_T + plotH - ((Math.max(yMin, Math.min(yMax, wpm)) - yMin) / ySpan) * plotH;

  const targetTopY = toY(165);
  const targetBottomY = toY(125);
  const coords = activeWpmPts.map((pt) => ({
    x: toX(pt.t_ms),
    y: toY(pt.wpm),
    wpm: pt.wpm,
    t_ms: pt.t_ms,
  }));
  const linePath = coords.map((c, idx) => `${idx === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPath =
    coords.length >= 2
      ? `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${(PAD_T + plotH).toFixed(1)} L${coords[0].x.toFixed(1)},${(PAD_T + plotH).toFixed(1)} Z`
      : "";

  const pauses = details?.pauses ?? [];
  const longestPauseMs = Math.max(
    details?.longest_pause_ms ?? 0,
    latestMetrics?.fluency?.longest_pause_ms ?? 0
  );
  const totalPauses = details?.total_pauses ?? pauses.length;

  const fillerEntries = Object.entries(details?.filler_breakdown ?? {});
  const totalFillers = details?.total_fillers ?? fillerEntries.reduce((acc, [, n]) => acc + n, 0);
  const fillersPerMin =
    details?.fillers_per_min !== undefined
      ? details.fillers_per_min
      : latestMetrics?.fluency?.fillers_per_min ?? 0;
  const maxFillerCount = fillerEntries.length > 0 ? fillerEntries[0][1] : 1;

  const fluencyScore = sessionScore?.fluency_score_0_100 ?? latestMetrics?.fluency?.score_0_100 ?? null;
  const paceScore = sessionScore?.pace_score_0_100 ?? latestMetrics?.pace?.score_0_100 ?? null;
  const steadinessScore = sessionScore?.steadiness_score_0_100 ?? latestMetrics?.steadiness?.score_0_100 ?? null;
  const clarityScore = sessionScore?.clarity_score_0_100 ?? latestMetrics?.clarity?.score_0_100 ?? null;

  const pitchStd = latestMetrics?.steadiness?.pitch_std_semitones ?? latestActivePt?.pitch_std_semitones ?? null;
  const rmsDrop = latestMetrics?.steadiness?.rms_drop_db ?? latestActivePt?.rms_drop_db ?? null;

  return (
    <div className="dd-backdrop" onClick={onClose}>
      <aside
        className="dd-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Delivery details"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="dd-head">
          <div>
            <span className="eyebrow">{mode === "live" ? "Live delivery" : "Session delivery"}</span>
            <h2 className="dd-title">Delivery details</h2>
            {subtitle && <p className="dd-sub">{subtitle}</p>}
          </div>
          <div className="dd-head-actions">
            <button
              type="button"
              className="mg-trigger"
              onClick={() => openMetricsGuide()}
              title="Open plain-English metrics guide"
            >
              ? Guide
            </button>
            <button
              type="button"
              className="dd-close"
              onClick={onClose}
              aria-label="Close delivery details"
            >
              ✕
            </button>
          </div>
        </div>

        <div className="dd-body">
          {/* 1. WPM over time */}
          <section className="dd-section">
            <div className="dd-section-head">
              <h3>Speaking pace (WPM)</h3>
              <span className="dd-chip">
                {mode === "live" && currentWpm !== null
                  ? `${currentWpm} WPM now`
                  : avgWpm !== null
                    ? `${avgWpm} WPM avg`
                    : "Target 125–165"}
              </span>
            </div>

            {activeWpmPts.length >= 2 ? (
              <div className="dd-chart-wrap">
                <svg viewBox={`0 0 ${W} ${H}`} className="dd-chart" role="img" aria-label="Words per minute over time">
                  {/* 125-165 WPM target zone */}
                  <rect
                    x={PAD_L}
                    y={targetTopY}
                    width={plotW}
                    height={Math.max(2, targetBottomY - targetTopY)}
                    className="dd-chart-zone"
                  />
                  <line
                    x1={PAD_L}
                    x2={W - PAD_R}
                    y1={targetTopY}
                    y2={targetTopY}
                    className="dd-chart-guide"
                  />
                  <line
                    x1={PAD_L}
                    x2={W - PAD_R}
                    y1={targetBottomY}
                    y2={targetBottomY}
                    className="dd-chart-guide"
                  />
                  <text x={PAD_L - 6} y={targetTopY + 3} textAnchor="end" className="dd-chart-label">
                    165
                  </text>
                  <text x={PAD_L - 6} y={targetBottomY + 3} textAnchor="end" className="dd-chart-label">
                    125
                  </text>

                  {areaPath && <path d={areaPath} className="dd-chart-area" />}
                  <path d={linePath} className="dd-chart-line" fill="none" />
                  {coords.map((c, idx) => (
                    <circle key={idx} cx={c.x} cy={c.y} r={coords.length > 30 ? 1.8 : 2.6} className="dd-chart-dot">
                      <title>{`${fmtTimestamp(c.t_ms)}: ${Math.round(c.wpm)} WPM`}</title>
                    </circle>
                  ))}

                  <text x={PAD_L} y={H - 6} textAnchor="start" className="dd-chart-label">
                    {fmtTimestamp(minT)}
                  </text>
                  <text x={PAD_L + plotW / 2} y={H - 6} textAnchor="middle" className="dd-chart-label">
                    {fmtTimestamp((minT + maxT) / 2)}
                  </text>
                  <text x={W - PAD_R} y={H - 6} textAnchor="end" className="dd-chart-label">
                    {fmtTimestamp(maxT)}
                  </text>
                </svg>
                <p className="dd-chart-note">
                  Shaded band marks the conversational target zone (125–165 WPM).
                  {avgWpm !== null && mode === "live" ? ` Session average: ${avgWpm} WPM.` : ""}
                </p>
              </div>
            ) : (
              <p className="dd-empty">
                {mode === "live"
                  ? "Speak for a few seconds to plot your rolling WPM timeline."
                  : "No WPM timeline was recorded for this saved session."}
              </p>
            )}
          </section>

          {/* 2. Pauses */}
          <section className="dd-section">
            <div className="dd-section-head">
              <h3>Pauses (≥ 1.0s)</h3>
              <span className="dd-chip">{totalPauses} total</span>
            </div>
            <div className="dd-stat-row">
              <div className="dd-stat-box">
                <span>Longest pause</span>
                <strong>{longestPauseMs > 0 ? fmtSeconds(longestPauseMs) : "—"}</strong>
              </div>
              <div className="dd-stat-box">
                <span>Long pauses (≥ 2s)</span>
                <strong>{pauses.filter((p) => p.duration_ms >= 2000).length}</strong>
              </div>
            </div>
            {pauses.length > 0 ? (
              <ul className="dd-pause-list">
                {pauses
                  .slice()
                  .reverse()
                  .slice(0, 8)
                  .map((p, idx) => (
                    <li
                      key={`${p.start_ms}-${idx}`}
                      className={`dd-pause-item${p.duration_ms >= 2000 ? " warn" : ""}`}
                    >
                      <span>At {fmtTimestamp(p.start_ms)}</span>
                      <strong>{fmtSeconds(p.duration_ms)}</strong>
                    </li>
                  ))}
              </ul>
            ) : (
              <p className="dd-empty">No pauses of 1.0s or longer detected.</p>
            )}
          </section>

          {/* 3. Filler words */}
          <section className="dd-section">
            <div className="dd-section-head">
              <h3>Filler words</h3>
              <span className="dd-chip">{fillersPerMin.toFixed(1)} / min</span>
            </div>
            <div className="dd-stat-row">
              <div className="dd-stat-box">
                <span>Total fillers</span>
                <strong>{totalFillers}</strong>
              </div>
              <div className="dd-stat-box">
                <span>Pace rate</span>
                <strong>{fillersPerMin.toFixed(1)}/min</strong>
              </div>
            </div>
            {fillerEntries.length > 0 ? (
              <ul className="dd-filler-list">
                {fillerEntries.slice(0, 6).map(([word, count]) => (
                  <li key={word} className="dd-filler-item">
                    <span className="dd-filler-word">“{word}”</span>
                    <span className="dd-filler-bar-track">
                      <span
                        className="dd-filler-bar-fill"
                        style={{ width: `${Math.max(12, Math.round((count / maxFillerCount) * 100))}%` }}
                      />
                    </span>
                    <strong className="dd-filler-count">{count}</strong>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="dd-empty">No filler words counted so far.</p>
            )}
          </section>

          {/* 4. Voice steadiness & clarity */}
          <section className="dd-section">
            <div className="dd-section-head">
              <h3>Voice steadiness &amp; clarity</h3>
            </div>
            <div className="dd-score-grid">
              <div className="dd-stat-box">
                <span>Fluency</span>
                <strong>{fluencyScore !== null ? `${Math.round(fluencyScore)}/100` : "—"}</strong>
              </div>
              <div className="dd-stat-box">
                <span>Pace</span>
                <strong>{paceScore !== null ? `${Math.round(paceScore)}/100` : "—"}</strong>
              </div>
              <div className="dd-stat-box">
                <span>Steadiness</span>
                <strong>{steadinessScore !== null ? `${Math.round(steadinessScore)}/100` : "—"}</strong>
              </div>
              <div className="dd-stat-box">
                <span>Clarity</span>
                <strong>{clarityScore !== null ? `${Math.round(clarityScore)}/100` : "—"}</strong>
              </div>
            </div>
            {(pitchStd !== null || rmsDrop !== null) && (
              <p className="dd-chart-note" style={{ marginTop: 10 }}>
                {pitchStd !== null ? `Pitch variation: ${pitchStd.toFixed(2)} st` : ""}
                {pitchStd !== null && rmsDrop !== null ? " · " : ""}
                {rmsDrop !== null ? `Volume drop: ${rmsDrop.toFixed(1)} dB` : ""}
              </p>
            )}
          </section>

          {/* 5. Camera presence */}
          <section className="dd-section">
            <div className="dd-section-head">
              <h3>Camera presence</h3>
            </div>
            {camera && camera.enabled === false ? (
              <p className="dd-empty">Camera is turned off for this session.</p>
            ) : camera?.calibrating ? (
              <p className="dd-empty">Calibrating to your resting eye-line and expression…</p>
            ) : camera && (camera.eye_contact_pct !== null || camera.composed_pct !== null) ? (
              <div className="dd-stat-row">
                <div className="dd-stat-box">
                  <span>Eye contact</span>
                  <strong>{camera.eye_contact_pct !== null ? `${camera.eye_contact_pct}%` : "—"}</strong>
                </div>
                <div className="dd-stat-box">
                  <span>Composed</span>
                  <strong>{camera.composed_pct !== null ? `${camera.composed_pct}%` : "—"}</strong>
                </div>
              </div>
            ) : (
              <p className="dd-empty">No camera presence data recorded yet.</p>
            )}
          </section>
        </div>
      </aside>
    </div>
  );
}
