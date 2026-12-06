import type { BrowserMpResult, BrowserMpState } from "@/lib/browser-mediapipe";

export type InterviewBeat = "opening" | "middle" | "closing";
export type CoachTone = "positive" | "neutral" | "info" | "warn" | "alert";

export interface VideoCoachFeedback {
  id: string;
  label: string;
  message: string;
  tone: CoachTone;
  urgent?: boolean;
}

export interface LiveCoachInput {
  hud: {
    t_ms?: number;
    calibrating?: boolean;
    face_detected?: boolean;
    expression?: {
      state: "smile" | "distress" | "neutral";
      escalated?: boolean;
    } | null;
    gaze?: {
      away: boolean;
      direction?: "center" | "left" | "right" | "down" | "up" | "off-frame";
      away_duration_s?: number;
    } | null;
    latest_nudge?: {
      t_ms: number;
      kind: string;
      message: string;
      severity: number;
    } | null;
  } | null;
  interviewerSpeaking: boolean;
  interviewStage: InterviewBeat;
  bridgeStatus: "checking" | "online" | "offline";
}

/** Derive on-device framing and opening readiness feedback during Setup. */
export function deriveSetupCoachFeedback(
  mpState: BrowserMpState,
  mpResult: BrowserMpResult | null
): VideoCoachFeedback {
  if (mpState === "idle" || mpState === "loading") {
    return {
      id: "setup-loading",
      label: "Coach",
      message: "Warming up presence coach…",
      tone: "info",
    };
  }
  if (mpState === "failed") {
    return {
      id: "setup-fallback",
      label: "Coach",
      message: "Camera ready — live visual coaching starts when you begin.",
      tone: "neutral",
    };
  }
  if (!mpResult) {
    return {
      id: "setup-no-face",
      label: "Framing",
      message: "Center your face in the frame so your coach can see you.",
      tone: "warn",
      urgent: true,
    };
  }

  const box = mpResult.face_box;
  if (box) {
    if (box.height > 0.68) {
      return {
        id: "setup-too-close",
        label: "Framing",
        message: "Sit a little further back so your head and shoulders fit cleanly.",
        tone: "warn",
        urgent: true,
      };
    }
    if (box.height < 0.17) {
      return {
        id: "setup-too-far",
        label: "Framing",
        message: "Move slightly closer to the camera.",
        tone: "warn",
        urgent: true,
      };
    }
    if (box.cx < 0.28 || box.cx > 0.72 || box.cy < 0.20 || box.cy > 0.74) {
      return {
        id: "setup-off-center",
        label: "Framing",
        message: "Center yourself in the frame with your eyes near the upper third.",
        tone: "warn",
        urgent: true,
      };
    }
  }

  if (
    !mpResult.pose_ok ||
    Math.abs(mpResult.head_yaw_deg) > 17 ||
    Math.abs(mpResult.head_pitch_deg) > 17
  ) {
    return {
      id: "setup-angle",
      label: "Eye contact",
      message: "Face the camera lens directly for steady eye contact.",
      tone: "warn",
      urgent: true,
    };
  }

  if ((mpResult.smile ?? 0) >= 0.30) {
    return {
      id: "setup-smile",
      label: "Opening",
      message: "Great opening smile — hold this warm look when you begin.",
      tone: "positive",
    };
  }

  return {
    id: "setup-ready",
    label: "Framing",
    message: "Framing looks good — start with a brief, warm smile when the interview begins.",
    tone: "positive",
  };
}

/** Derive pure-text live coaching cues from calibrated gaze, expression, and interview beat. */
export function deriveLiveCoachFeedback({
  hud,
  interviewerSpeaking,
  interviewStage,
  bridgeStatus,
}: LiveCoachInput): VideoCoachFeedback {
  if (bridgeStatus === "offline") {
    return {
      id: "live-offline",
      label: "Coach",
      message: "Visual coach paused while reconnecting…",
      tone: "neutral",
    };
  }

  if (!hud || hud.calibrating) {
    return {
      id: "live-calibrating",
      label: "Calibrating",
      message: "Calibrating your resting look — face the camera lens.",
      tone: "info",
    };
  }

  if (hud.face_detected === false || hud.gaze?.direction === "off-frame") {
    return {
      id: "live-off-frame",
      label: "Framing",
      message: "Out of frame — re-center your face toward the camera.",
      tone: "warn",
      urgent: true,
    };
  }

  if (hud.expression?.state === "distress" && hud.expression?.escalated) {
    return {
      id: "live-distress-high",
      label: "Relax",
      message: "Distress detected — take a slow breath, relax your eyebrows and unclench your jaw.",
      tone: "alert",
      urgent: true,
    };
  }

  if (hud.expression?.state === "distress") {
    return {
      id: "live-distress",
      label: "Relax",
      message: "Distress detected — take a breath and relax your eyebrows and jaw.",
      tone: "warn",
      urgent: true,
    };
  }

  if (interviewerSpeaking) {
    if (hud.expression?.state === "smile") {
      return {
        id: "live-listen-smile",
        label: "Listening",
        message: "Warm listening expression — nod lightly while the interviewer speaks.",
        tone: "positive",
      };
    }
    return {
      id: "live-listen-neutral",
      label: "Listening",
      message: "Good listening posture — nod lightly while the interviewer speaks.",
      tone: "neutral",
    };
  }

  if (hud.gaze?.away && (hud.gaze.away_duration_s ?? 0) >= 1.4) {
    switch (hud.gaze.direction) {
      case "down":
        return {
          id: "live-gaze-down",
          label: "Eye contact",
          message: "Looking down — lift your eyes back to the camera lens.",
          tone: "warn",
          urgent: true,
        };
      case "up":
        return {
          id: "live-gaze-up",
          label: "Eye contact",
          message: "Looking up — bring your eyes back to the camera lens.",
          tone: "warn",
          urgent: true,
        };
      case "left":
      case "right":
        return {
          id: "live-gaze-side",
          label: "Eye contact",
          message: "Eyes drifted off-camera — re-anchor on the lens.",
          tone: "warn",
          urgent: true,
        };
      default:
        return {
          id: "live-gaze-away",
          label: "Eye contact",
          message: "Bring your eyes back to the camera lens.",
          tone: "warn",
          urgent: true,
        };
    }
  }

  if (interviewStage === "opening") {
    if (hud.expression?.state === "smile") {
      return {
        id: "live-open-smile",
        label: "Opening",
        message: "Great opening smile — warm and welcoming.",
        tone: "positive",
      };
    }
    return {
      id: "live-open-prompt",
      label: "Opening",
      message: "Opening moment — give a brief smile to start warm.",
      tone: "info",
    };
  }

  if (interviewStage === "closing") {
    if (hud.expression?.state === "smile") {
      return {
        id: "live-close-smile",
        label: "Closing",
        message: "Great closing smile — strong final impression.",
        tone: "positive",
      };
    }
    return {
      id: "live-close-prompt",
      label: "Closing",
      message: "Wrapping up — finish with a brief, confident smile.",
      tone: "info",
    };
  }

  if (hud.expression?.state === "smile") {
    return {
      id: "live-smile",
      label: "Presence",
      message: "Warm, engaged expression.",
      tone: "positive",
    };
  }

  return {
    id: "live-neutral",
    label: "Presence",
    message: "Neutral face & steady eye contact — calm and composed.",
    tone: "positive",
  };
}

/** Static coach cue shown if the camera remains open during Review. */
export function deriveReviewCoachFeedback(): VideoCoachFeedback {
  return {
    id: "review-done",
    label: "Coach",
    message: "Interview complete — review your full debrief on the right.",
    tone: "neutral",
  };
}
