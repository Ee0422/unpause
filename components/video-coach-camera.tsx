"use client";

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import {
  detectBrowserFaceSignals,
  getBrowserFaceLandmarkerState,
  initBrowserFaceLandmarker,
  type BrowserMpResult,
  type BrowserMpState,
} from "@/lib/browser-mediapipe";
import {
  deriveLiveCoachFeedback,
  deriveReviewCoachFeedback,
  deriveSetupCoachFeedback,
  type InterviewBeat,
  type VideoCoachFeedback,
} from "@/lib/video-coach-feedback";

export type PracticePhase = "setup" | "live" | "review";

export interface ExpressionState {
  state: "smile" | "distress" | "neutral";
  smile: number | null;
  distress: number | null;
  neutral: number | null;
  escalated?: boolean;
  adapted?: boolean;
}

export interface GazeState {
  away: boolean;
  direction?: "center" | "left" | "right" | "down" | "up" | "off-frame";
  away_duration_s?: number;
}

export interface FirstImpression {
  headline: string;
  note: string;
  ready: boolean;
  details?: {
    garment?: string | null;
    palette?: string;
    grooming?: string;
  };
}

export interface ReviewMoment {
  t_ms: number;
  time_label: string;
  segment: string;
  kind: "concern" | "strength";
  headline: string;
  note: string;
}

export interface ReviewImprovement {
  title: string;
  interviewer_note: string;
  next_move: string;
}

export interface VideoInterviewerReview {
  overall_impression: string;
  first_impression: FirstImpression | null;
  strengths: string[];
  improvements: ReviewImprovement[];
  timeline_moments: ReviewMoment[];
  stats: {
    session_duration_s: number;
    observed_duration_s: number;
    eye_contact_pct: number | null;
    composed_pct: number | null;
  };
}

interface FrameResponse {
  ok: boolean;
  offline?: boolean;
  t_ms?: number;
  calibrating?: boolean;
  adapted?: boolean;
  face_detected?: boolean;
  expression?: ExpressionState | null;
  gaze?: GazeState | null;
  latest_nudge?: {
    t_ms: number;
    kind: string;
    message: string;
    severity: number;
  } | null;
}

interface VideoCoachCameraProps {
  sessionId: string;
  phase: PracticePhase;
  segmentLabel: string;
  enabled: boolean;
  interviewerSpeaking?: boolean;
  /** Shown on the interviewer panel when self-view is hidden or the camera is off. */
  interviewerName?: string;
  /** True while the floor is open for the candidate's answer. */
  candidateTurn?: boolean;
  interviewStage?: InterviewBeat;
  bridgeStatus: "checking" | "online" | "offline";
  onBridgeOffline?: () => void;
  onRetryBridge?: () => void;
}

const SELF_VIEW_STORAGE_KEY = "unpause_hide_self_view";
const COACH_HIDDEN_STORAGE_KEY = "unpause_hide_video_coach";
const COACH_HOLD_MS = 1200;

/**
 * What fills the camera tile when the candidate is not watching themselves:
 * the interviewer, like the other side of a video call.
 */
function InterviewerPresence({
  name,
  phase,
  speaking,
  candidateTurn,
  note,
  action,
}: {
  name: string;
  phase: PracticePhase;
  speaking: boolean;
  candidateTurn: boolean;
  note: string;
  action?: ReactNode;
}) {
  const initial = name.replace(/^your\s+/i, "").trim().charAt(0).toUpperCase() || "I";
  const status =
    phase === "setup"
      ? "Ready when you are"
      : phase === "review"
        ? "Interview finished"
        : speaking
          ? "Speaking…"
          : candidateTurn
            ? "Your turn — listening"
            : "Thinking…";
  return (
    <div className="vc-presence">
      <div className={`vc-presence-avatar${speaking && phase === "live" ? " speaking" : ""}`}>
        <span>{initial}</span>
      </div>
      <p className="vc-presence-name">{name}</p>
      <p className={`vc-presence-status${candidateTurn && phase === "live" ? " go" : ""}`}>{status}</p>
      <p className="vc-presence-note">{note}</p>
      {action}
    </div>
  );
}

function clampPct(v: number | null | undefined) {
  if (v === null || v === undefined || Number.isNaN(v)) return 0;
  return Math.max(0, Math.min(100, Math.round(v * 100)));
}

function formatGazeLabel(gaze: GazeState | null | undefined) {
  if (!gaze || !gaze.away || gaze.direction === "center") return "On camera";
  switch (gaze.direction) {
    case "down":
      return "Looking down";
    case "up":
      return "Looking up";
    case "left":
      return "Looking left";
    case "right":
      return "Looking right";
    case "off-frame":
      return "Out of frame";
    default:
      return "Looking away";
  }
}

export default function VideoCoachCamera({
  sessionId,
  phase,
  segmentLabel,
  enabled,
  interviewerSpeaking = false,
  interviewerName = "Your interviewer",
  candidateTurn = false,
  interviewStage = "middle",
  bridgeStatus,
  onBridgeOffline,
  onRetryBridge,
}: VideoCoachCameraProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef(false);
  const onBridgeOfflineRef = useRef(onBridgeOffline);
  onBridgeOfflineRef.current = onBridgeOffline;
  const segmentLabelRef = useRef(segmentLabel);
  segmentLabelRef.current = segmentLabel;

  const [camStatus, setCamStatus] = useState<"starting" | "ready" | "paused" | "error">("starting");
  const [camError, setCamError] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [checkingPre, setCheckingPre] = useState(false);
  const [preCheck, setPreCheck] = useState<FirstImpression | null>(null);
  const [preCheckError, setPreCheckError] = useState<string | null>(null);
  const [hud, setHud] = useState<FrameResponse | null>(null);
  const [mpState, setMpState] = useState<BrowserMpState>(() => getBrowserFaceLandmarkerState());
  const [setupSignal, setSetupSignal] = useState<BrowserMpResult | null>(null);
  // Hides the candidate's own video without stopping the camera, so eye contact
  // and framing are still observed. Remembered between sessions.
  const [selfViewHidden, setSelfViewHidden] = useState(false);
  const [coachHidden, setCoachHidden] = useState(false);

  useEffect(() => {
    try {
      setSelfViewHidden(window.localStorage.getItem(SELF_VIEW_STORAGE_KEY) === "1");
      setCoachHidden(window.localStorage.getItem(COACH_HIDDEN_STORAGE_KEY) === "1");
    } catch {}
  }, []);

  const toggleSelfView = useCallback(() => {
    setSelfViewHidden((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(SELF_VIEW_STORAGE_KEY, next ? "1" : "0");
      } catch {}
      return next;
    });
  }, []);

  const toggleCoachHidden = useCallback(() => {
    setCoachHidden((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(COACH_HIDDEN_STORAGE_KEY, next ? "1" : "0");
      } catch {}
      return next;
    });
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startCamera = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setCamStatus("error");
      setCamError("Camera is unavailable in this browser.");
      return;
    }
    stopCamera();
    setCamStatus("starting");
    setCamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
      setCamStatus("ready");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Could not access your camera.";
      setCamStatus("error");
      setCamError(msg);
    }
  }, [stopCamera]);

  useEffect(() => {
    if (enabled) {
      startCamera();
    } else {
      stopCamera();
      setCamStatus("paused");
    }
    return () => {
      stopCamera();
    };
  }, [enabled, startCamera, stopCamera]);

  useEffect(() => {
    if (phase === "live") {
      setPreCheck(null);
      setPreCheckError(null);
    } else if (phase === "setup") {
      setHud(null);
    }
  }, [phase]);

  const drawMirroredFrame = useCallback((): HTMLCanvasElement | null => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
      return null;
    }
    if (!canvasRef.current) {
      canvasRef.current = document.createElement("canvas");
    }
    const canvas = canvasRef.current;
    const targetW = Math.min(640, video.videoWidth);
    const targetH = Math.max(1, Math.round((video.videoHeight / video.videoWidth) * targetW));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.save();
    ctx.translate(targetW, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, targetW, targetH);
    ctx.restore();
    return canvas;
  }, []);

  const captureJpegBlob = useCallback((): Promise<Blob | null> => {
    const canvas = drawMirroredFrame();
    if (!canvas) {
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.72);
    });
  }, [drawMirroredFrame]);

  useEffect(() => {
    if (!enabled || camStatus !== "ready") return;
    let cancelled = false;
    setMpState(getBrowserFaceLandmarkerState());
    void initBrowserFaceLandmarker().then(() => {
      if (!cancelled) {
        setMpState(getBrowserFaceLandmarkerState());
      }
    });
    return () => {
      cancelled = true;
    };
  }, [enabled, camStatus]);

  // Run lightweight on-device framing & presence checks during Setup without backend calls.
  useEffect(() => {
    if (!enabled || phase !== "setup" || camStatus !== "ready" || mpState !== "ready") {
      setSetupSignal(null);
      return;
    }
    const sampleSetup = () => {
      const canvas = drawMirroredFrame();
      if (!canvas) return;
      setSetupSignal(detectBrowserFaceSignals(canvas));
    };
    sampleSetup();
    const id = setInterval(sampleSetup, 350);
    return () => {
      clearInterval(id);
    };
  }, [enabled, phase, camStatus, mpState, drawMirroredFrame]);

  // Quietly observe video frames during live interview.
  useEffect(() => {
    if (!enabled || phase !== "live" || camStatus !== "ready" || bridgeStatus !== "online") return;

    let cancelled = false;
    const tick = async () => {
      if (cancelled || inFlightRef.current) return;
      inFlightRef.current = true;
      try {
        const useBrowserMp = getBrowserFaceLandmarkerState() === "ready";
        let headers: Record<string, string>;
        let body: BodyInit;

        if (useBrowserMp) {
          const canvas = drawMirroredFrame();
          if (!canvas || cancelled) return;
          const mpResult = detectBrowserFaceSignals(canvas);
          headers = {
            "Content-Type": "application/json",
            "X-Session-Id": sessionId,
            "X-Coach-Segment": segmentLabelRef.current,
            "X-Coach-Observing": "1",
          };
          body = JSON.stringify({ browser_mp: true, mp_result: mpResult });
        } else {
          const blob = await captureJpegBlob();
          if (!blob || cancelled) return;
          headers = {
            "Content-Type": "image/jpeg",
            "X-Session-Id": sessionId,
            "X-Coach-Segment": segmentLabelRef.current,
            "X-Coach-Observing": "1",
          };
          body = blob;
        }

        const res = await fetch("/api/video-coach/frame", {
          method: "POST",
          headers,
          body,
        });
        const data: FrameResponse = await res.json();
        if (cancelled) return;
        if (data.offline) {
          onBridgeOfflineRef.current?.();
          return;
        }
        if (data.ok) {
          setHud(data);
        }
      } catch {
        // Ignore transient frame failures.
      } finally {
        inFlightRef.current = false;
      }
    };

    void tick();
    const id = setInterval(tick, 250);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [enabled, phase, sessionId, camStatus, bridgeStatus, drawMirroredFrame, captureJpegBlob]);

  const runFramingCheck = useCallback(async () => {
    if (checkingPre || bridgeStatus !== "online" || camStatus !== "ready") return;
    setCheckingPre(true);
    setPreCheckError(null);
    try {
      const blob = await captureJpegBlob();
      const headers: Record<string, string> = { "X-Session-Id": sessionId };
      if (blob) {
        headers["Content-Type"] = "image/jpeg";
      }
      const res = await fetch("/api/video-coach/outfit-check", {
        method: "POST",
        headers,
        body: blob || undefined,
      });
      const data = await res.json();
      if (data?.offline) {
        onBridgeOffline?.();
        return;
      }
      if (!data?.ok) {
        setPreCheckError(data?.error || "Could not check framing right now.");
        return;
      }
      if (data.first_impression) {
        setPreCheck(data.first_impression);
      }
    } catch {
      setPreCheckError("Framing check failed. Please try again.");
    } finally {
      setCheckingPre(false);
    }
  }, [checkingPre, bridgeStatus, camStatus, sessionId, captureJpegBlob, onBridgeOffline]);

  const toggleCameraPause = useCallback(() => {
    if (camStatus === "ready") {
      stopCamera();
      setCamStatus("paused");
    } else {
      startCamera();
    }
  }, [camStatus, stopCamera, startCamera]);

  // Hidden developer shortcut D to inspect calibrated live signals if needed.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || (e.target as HTMLElement | null)?.isContentEditable) {
        return;
      }
      if (e.key === "d" || e.key === "D") {
        setShowDetails((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const rawCoachFeedback: VideoCoachFeedback =
    phase === "setup"
      ? deriveSetupCoachFeedback(mpState, setupSignal)
      : phase === "live"
        ? deriveLiveCoachFeedback({
            hud,
            interviewerSpeaking,
            interviewStage,
            bridgeStatus,
          })
        : deriveReviewCoachFeedback();

  const [displayedCoach, setDisplayedCoach] = useState<VideoCoachFeedback>(rawCoachFeedback);
  const lastSwitchAtRef = useRef<number>(0);
  const prevPhaseRef = useRef<PracticePhase>(phase);

  useEffect(() => {
    const phaseChanged = prevPhaseRef.current !== phase;
    if (phaseChanged) {
      prevPhaseRef.current = phase;
    }

    if (rawCoachFeedback.id === displayedCoach.id) {
      if (
        rawCoachFeedback.message !== displayedCoach.message ||
        rawCoachFeedback.tone !== displayedCoach.tone ||
        rawCoachFeedback.label !== displayedCoach.label
      ) {
        setDisplayedCoach(rawCoachFeedback);
      }
      return;
    }

    const now = Date.now();
    const elapsed = now - lastSwitchAtRef.current;
    const immediate =
      phaseChanged ||
      Boolean(rawCoachFeedback.urgent) ||
      (Boolean(displayedCoach.urgent) && !rawCoachFeedback.urgent) ||
      elapsed >= COACH_HOLD_MS;

    if (immediate) {
      lastSwitchAtRef.current = now;
      setDisplayedCoach(rawCoachFeedback);
      return;
    }

    const timer = setTimeout(() => {
      lastSwitchAtRef.current = Date.now();
      setDisplayedCoach(rawCoachFeedback);
    }, Math.max(0, COACH_HOLD_MS - elapsed));
    return () => clearTimeout(timer);
  }, [rawCoachFeedback, displayedCoach, phase]);

  if (!enabled) {
    return (
      <div className="room-camera room-camera-plain vc-camera" aria-label="Voice-only session">
        <InterviewerPresence
          name={interviewerName}
          phase={phase}
          speaking={interviewerSpeaking}
          candidateTurn={candidateTurn}
          note="Voice-only practice. Your answers, follow-ups and debrief work in full."
          action={
            bridgeStatus === "offline" && onRetryBridge ? (
              <button type="button" className="vc-btn" onClick={onRetryBridge}>
                Retry connection
              </button>
            ) : undefined
          }
        />
      </div>
    );
  }

  const expr = hud?.expression;
  const gaze = hud?.gaze;
  const gazeDrifting =
    phase === "live" && !interviewerSpeaking && Boolean(gaze?.away && (gaze.away_duration_s ?? 0) >= 1.5);

  const statusText = (() => {
    if (bridgeStatus === "offline") return "Offline";
    if (bridgeStatus === "checking") return "Connecting…";
    if (phase === "setup") return "Ready";
    if (phase === "review") return "Complete";
    if (interviewerSpeaking) return "Interviewer speaking";
    if (gazeDrifting) return formatGazeLabel(gaze);
    return "Listening";
  })();

  const statusDotClass =
    bridgeStatus !== "online"
      ? "vc-dot-off"
      : phase === "setup" || phase === "review"
        ? "vc-dot-idle"
        : interviewerSpeaking
          ? "vc-dot-cal"
          : gazeDrifting
            ? "vc-dot-warn"
            : "vc-dot-live";

  return (
    <div className="room-camera room-camera-plain vc-camera" aria-label="Interview camera">
      <video
        ref={videoRef}
        className="vc-video"
        autoPlay
        playsInline
        muted
        style={{ opacity: camStatus === "ready" && !selfViewHidden ? 1 : 0 }}
      />

      {camStatus === "ready" && selfViewHidden && (
        <InterviewerPresence
          name={interviewerName}
          phase={phase}
          speaking={interviewerSpeaking}
          candidateTurn={candidateTurn}
          note="Self-view hidden. Your camera is still on and eye contact still counts, so look at the lens."
          action={
            <button type="button" className="vc-btn" onClick={toggleSelfView}>
              Show me
            </button>
          }
        />
      )}

      {camStatus !== "ready" && (
        <div className="vc-cam-fallback">
          <p className="vc-cam-fallback-title">
            {camStatus === "starting"
              ? "Opening camera…"
              : camStatus === "paused"
                ? "Camera paused"
                : "Camera unavailable"}
          </p>
          {camError && <p className="vc-cam-fallback-sub">{camError}</p>}
          {camStatus !== "starting" && (
            <button type="button" className="vc-btn" onClick={startCamera}>
              {camStatus === "paused" ? "Resume" : "Retry"}
            </button>
          )}
        </div>
      )}

      {/* Minimal top bar */}
      <div className="vc-topbar">
        <span className="vc-pill vc-status-pill">
          <span className={`vc-dot ${statusDotClass}`} aria-hidden="true" />
          {statusText}
        </span>

        <div className="vc-actions">
          {phase === "setup" && bridgeStatus === "online" && camStatus === "ready" && (
            <button
              type="button"
              className="vc-btn"
              onClick={runFramingCheck}
              disabled={checkingPre}
            >
              {checkingPre ? "Checking…" : "Check framing"}
            </button>
          )}
          {camStatus === "ready" && !selfViewHidden && (
            <button
              type="button"
              className="vc-btn"
              onClick={toggleSelfView}
              title="Hide your own video. The camera keeps reading eye contact."
            >
              Hide me
            </button>
          )}
          <button type="button" className="vc-btn" onClick={toggleCameraPause}>
            {camStatus === "ready" ? "Pause" : "Resume"}
          </button>
        </div>
      </div>

      {/* Toggleable live face & gaze signal inspector (D key or click) */}
      {phase === "live" && bridgeStatus === "online" && camStatus === "ready" && (
        <button
          type="button"
          className={`vc-btn vc-face-toggle${showDetails ? " active" : ""}`}
          onClick={() => setShowDetails((v) => !v)}
          aria-pressed={showDetails}
          title="Toggle live face & gaze signal breakdown (D)"
        >
          {showDetails ? "Face analysis: On (D)" : "Press D: Face analysis"}
        </button>
      )}

      {showDetails && bridgeStatus === "online" && phase === "live" && (
        <div className="vc-panel" role="region" aria-label="Live face analysis">
          <div className="vc-panel-head">
            <span>Face analysis</span>
            <button
              type="button"
              className="vc-panel-close"
              onClick={() => setShowDetails(false)}
              aria-label="Hide face analysis"
            >
              Hide (D)
            </button>
          </div>
          <div className="vc-bars">
            {(["smile", "distress", "neutral"] as const).map((key) => {
              const pct = clampPct(expr?.[key]);
              const active = expr?.state === key;
              return (
                <div key={key} className={`vc-bar-row${active ? " active" : ""}`}>
                  <span className="vc-bar-label">
                    {key}
                    {active ? " *" : ""}
                  </span>
                  <div className="vc-bar-track">
                    <div className={`vc-bar-fill vc-bar-${key}`} style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
            <div className="vc-debug-meta">
              <span>{formatGazeLabel(gaze)}</span>
              <span>{hud?.adapted ? "Calibrated" : "Calibrating"}</span>
            </div>
          </div>
        </div>
      )}

      {/* Framing & presentation check result (Setup only) */}
      {phase === "setup" && (preCheck || preCheckError) && (
        <div className="vc-precheck">
          <div className="vc-precheck-head">
            <strong>{preCheckError ? "Framing check" : preCheck?.headline}</strong>
            <button
              type="button"
              className="vc-link-btn"
              onClick={() => {
                setPreCheck(null);
                setPreCheckError(null);
              }}
            >
              Close
            </button>
          </div>
          <p className="vc-precheck-note">{preCheckError || preCheck?.note}</p>
        </div>
      )}

      {/* Bottom pure-text coach feedback overlay (Setup & Live when camera is open) */}
      {camStatus === "ready" && !(phase === "setup" && (preCheck || preCheckError)) && (
        !coachHidden ? (
          <div
            className={`vc-coach-bar vc-coach-${displayedCoach.tone}`}
            role="status"
            aria-live="polite"
          >
            <div className="vc-coach-content">
              <span className="vc-coach-dot" aria-hidden="true" />
              <span className="vc-coach-tag">{displayedCoach.label}</span>
              <span className="vc-coach-msg">{displayedCoach.message}</span>
            </div>
            <button
              type="button"
              className="vc-coach-hide"
              onClick={toggleCoachHidden}
              aria-label="Hide coach feedback"
            >
              Hide
            </button>
          </div>
        ) : (
          <button
            type="button"
            className="vc-btn vc-coach-restore"
            onClick={toggleCoachHidden}
            aria-label="Show coach feedback"
          >
            Coach
          </button>
        )
      )}
    </div>
  );
}
