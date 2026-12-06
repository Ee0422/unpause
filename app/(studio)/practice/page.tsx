"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import VideoCoachCamera, { type PracticePhase } from "@/components/video-coach-camera";
import DebriefView, { FeedbackIssues } from "@/components/debrief-view";
import {
  MAX_SAVED_DEBRIEFS,
  ROOM_PHASE_EVENT,
  fmtDateLabel,
  loadHistory,
  persistHistory,
  type FeedbackIssue,
  type SavedDebrief,
  type SessionSummary,
} from "@/lib/debriefs";
import {
  BrowserMicStreamer,
  DEFAULT_VOICE_ID,
  UnifiedSpeechPlayer,
  VOICE_PRESETS,
  type VoicePreset,
} from "@/lib/browser-audio";

type InterviewMode = "adaptive" | "free";
type TurnStage = "asking" | "answering" | "evaluating" | "feedback";
type CueTiming = "natural" | "immediate";

interface BrowserMicDevice {
  deviceId: string;
  label: string;
}

interface TranscriptWord {
  word: string;
  start_ms: number;
  end_ms: number;
  disfluency: string | null;
}

interface SpokenCueItem {
  id: number;
  text: string;
  kind: string;
  t_ms: number;
}

interface AudioStateResponse {
  ok: boolean;
  t_ms: number;
  mic: {
    is_speech: boolean;
    rms_dbfs: number;
    gated_tts: boolean;
  };
  metrics: {
    has_sufficient_speech: boolean;
    pace: { wpm: number; passed: boolean; score_0_100: number };
    fluency: { fillers_per_min: number; longest_pause_ms: number; passed: boolean; score_0_100: number };
    steadiness: { rms_drop_db: number; pitch_std_semitones: number; passed: boolean; score_0_100: number };
    clarity: { passed: boolean; score_0_100: number };
  } | null;
  transcript: {
    text: string;
    recent_words: TranscriptWord[];
    word_count: number;
  };
  latest_alert: {
    event_id: string;
    dimension: string;
    cue_text: string;
    t_ms: number;
  } | null;
  spoken_cues_queue?: SpokenCueItem[];
}

interface TurnFeedback {
  no_speech?: boolean;
  headline: string;
  issues?: FeedbackIssue[];
  what_worked: string;
  to_sharpen: string;
  followup_question: string;
  spoken_response?: string;
}

interface TurnDelivery {
  wpm: number | null;
  fillers_count: number;
  longest_pause_ms: number;
  eye_contact_pct: number | null;
}

const SESSION_STORAGE_KEY = "unpause_session_id";
const VOICE_STORAGE_KEY = "unpause_voice_id";
const CUE_TIMING_STORAGE_KEY = "unpause_cue_timing";

const ROOM_STEPS: { phase: PracticePhase; label: string }[] = [
  { phase: "setup", label: "Set up" },
  { phase: "live", label: "Interview" },
  { phase: "review", label: "Debrief" },
];

const fallbackQuestions = [
  "Tell me about a project you led or built — what actually changed because of your work?",
  "Tell me about a time something didn't go as planned. How did you handle it?",
  "Describe a tough decision you made without having all the information you wanted.",
];

function fmt(s: number) {
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, "0")}`;
}

export default function PracticeRoom() {
  const [sessionId, setSessionId] = useState("local");
  const [phase, setPhase] = useState<PracticePhase>("setup");
  const [mode, setMode] = useState<InterviewMode>("adaptive");
  const [role, setRole] = useState("");
  const [resumeOpen, setResumeOpen] = useState(false);
  const [resumeText, setResumeText] = useState("");
  const [resumeName, setResumeName] = useState<string | null>(null);
  const [parsingResume, setParsingResume] = useState(false);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [devices, setDevices] = useState<BrowserMicDevice[]>([]);
  const [selectedDevice, setSelectedDevice] = useState("");
  const [voicePresets, setVoicePresets] = useState<VoicePreset[]>(VOICE_PRESETS);
  const [voiceId, setVoiceId] = useState(DEFAULT_VOICE_ID);
  const [interviewerVoice, setInterviewerVoice] = useState(true);
  const [spokenDeliveryCues, setSpokenDeliveryCues] = useState(true);
  const [cueTiming, setCueTiming] = useState<CueTiming>("natural");
  const [cameraEnabled, setCameraEnabled] = useState(true);

  const [bridgeStatus, setBridgeStatus] = useState<"checking" | "online" | "offline">("checking");
  const [starting, setStarting] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);

  const [questions, setQuestions] = useState<string[]>(fallbackQuestions);
  const [qIndex, setQIndex] = useState(0);
  const [isFollowup, setIsFollowup] = useState(false);
  const [activeQuestion, setActiveQuestion] = useState(fallbackQuestions[0]);
  const [turnStage, setTurnStage] = useState<TurnStage>("answering");
  const [turnFeedback, setTurnFeedback] = useState<TurnFeedback | null>(null);
  const [turnDelivery, setTurnDelivery] = useState<TurnDelivery | null>(null);

  const [seconds, setSeconds] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [interviewerSpeaking, setInterviewerSpeaking] = useState(false);
  const [audioState, setAudioState] = useState<AudioStateResponse | null>(null);
  const [summary, setSummary] = useState<SessionSummary | null>(null);
  const [savedDebriefs, setSavedDebriefs] = useState<SavedDebrief[]>([]);
  const [activeSavedId, setActiveSavedId] = useState<string | null>(null);

  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const phaseRef = useRef<PracticePhase>("setup");
  const sessionIdRef = useRef(sessionId);
  const voiceIdRef = useRef(voiceId);
  const micRef = useRef<BrowserMicStreamer | null>(null);
  const playerRef = useRef<UnifiedSpeechPlayer | null>(null);
  const lastSpokenCueIdRef = useRef(0);
  // Bumped whenever a turn starts or the session ends, so a question that is still
  // being spoken never opens the floor for a turn that has already been abandoned.
  const turnTokenRef = useRef(0);

  phaseRef.current = phase;
  sessionIdRef.current = sessionId;
  voiceIdRef.current = voiceId;

  const stopTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const startTimer = useCallback(() => {
    stopTimer();
    setSeconds(0);
    timerRef.current = setInterval(() => {
      setSeconds((s) => s + 1);
    }, 1000);
  }, [stopTimer]);

  const refreshBrowserMics = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const mics = list
        .filter((d) => d.kind === "audioinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Microphone ${idx + 1}`,
        }));
      setDevices(mics);
    } catch {
      // Ignore permission-restricted enumeration until interview begins.
    }
  }, []);

  const checkBridge = useCallback(async () => {
    try {
      const sid = sessionIdRef.current;
      const hRes = await fetch("/api/video-coach/health", {
        cache: "no-store",
        headers: { "X-Session-Id": sid },
      });
      const h = await hRes.json();
      if (h?.ok) {
        setBridgeStatus("online");
        const vRes = await fetch("/api/video-coach/voices", {
          cache: "no-store",
          headers: { "X-Session-Id": sid },
        }).catch(() => null);
        if (vRes) {
          const vData = await vRes.json().catch(() => null);
          if (vData?.ok && Array.isArray(vData.voices) && vData.voices.length > 0) {
            setVoicePresets(vData.voices);
          }
        }
        return true;
      }
      setBridgeStatus("offline");
      return false;
    } catch {
      setBridgeStatus("offline");
      return false;
    }
  }, []);

  useEffect(() => {
    let sid = "local";
    try {
      const existing = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (existing) {
        sid = existing;
      } else if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
        sid = crypto.randomUUID().slice(0, 16);
        window.sessionStorage.setItem(SESSION_STORAGE_KEY, sid);
      }
    } catch {
      sid = `tab_${Math.random().toString(36).slice(2, 10)}`;
    }
    setSessionId(sid);
    sessionIdRef.current = sid;

    try {
      const savedVoice = window.localStorage.getItem(VOICE_STORAGE_KEY);
      if (savedVoice) {
        setVoiceId(savedVoice);
        voiceIdRef.current = savedVoice;
      }
      const savedTiming = window.localStorage.getItem(CUE_TIMING_STORAGE_KEY);
      if (savedTiming === "natural" || savedTiming === "immediate") {
        setCueTiming(savedTiming);
      }
    } catch {}

    setSavedDebriefs(loadHistory());

    const mic = new BrowserMicStreamer();
    micRef.current = mic;
    const player = new UnifiedSpeechPlayer((playing) => {
      setInterviewerSpeaking(playing);
      mic.setTtsPlaying(playing);
    });
    playerRef.current = player;

    refreshBrowserMics();
    checkBridge();

    return () => {
      stopTimer();
      player.stop();
      mic.stop();
      if (phaseRef.current === "live") {
        fetch("/api/video-coach/session-end", {
          method: "POST",
          headers: { "X-Session-Id": sessionIdRef.current },
          keepalive: true,
        }).catch(() => {});
      }
    };
  }, [checkBridge, refreshBrowserMics, stopTimer]);

  // Let the site header know whether an interview is live, so its button can end
  // the session properly (with a debrief) instead of silently leaving.
  useEffect(() => {
    window.dispatchEvent(new CustomEvent(ROOM_PHASE_EVENT, { detail: phase }));
  }, [phase]);
  useEffect(() => {
    return () => {
      window.dispatchEvent(new CustomEvent(ROOM_PHASE_EVENT, { detail: "setup" }));
    };
  }, []);

  useEffect(() => {
    if (bridgeStatus !== "offline") return;
    const id = setInterval(() => {
      checkBridge();
    }, 5000);
    return () => clearInterval(id);
  }, [bridgeStatus, checkBridge]);

  useEffect(() => {
    if (phase !== "live" || bridgeStatus !== "online") return;
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch("/api/video-coach/audio-state", {
          cache: "no-store",
          headers: { "X-Session-Id": sessionIdRef.current },
        });
        const data: AudioStateResponse = await res.json();
        if (!cancelled && data?.ok) {
          setAudioState(data);
        }
      } catch {
        // Ignore transient poll errors.
      }
    };
    poll();
    const id = setInterval(poll, 250);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [phase, bridgeStatus]);

  // Speak queued delivery cues through the exact same unified voice player.
  useEffect(() => {
    if (phase !== "live" || turnStage !== "answering" || !spokenDeliveryCues) return;
    const queue = audioState?.spoken_cues_queue;
    if (!queue || queue.length === 0) return;
    const newest = queue[queue.length - 1];
    if (newest && newest.id > lastSpokenCueIdRef.current) {
      lastSpokenCueIdRef.current = newest.id;
      playerRef.current?.speak(newest.text, voiceIdRef.current, sessionIdRef.current, {
        interrupt: cueTiming === "immediate",
      });
    }
  }, [audioState?.spoken_cues_queue, phase, turnStage, spokenDeliveryCues, cueTiming]);

  const handleVoiceChange = (nextVoice: string) => {
    setVoiceId(nextVoice);
    voiceIdRef.current = nextVoice;
    try {
      window.localStorage.setItem(VOICE_STORAGE_KEY, nextVoice);
    } catch {}
  };

  const handleCueTimingChange = (nextTiming: CueTiming) => {
    setCueTiming(nextTiming);
    try {
      window.localStorage.setItem(CUE_TIMING_STORAGE_KEY, nextTiming);
    } catch {}
  };

  const speakPrompt = useCallback(
    (text: string, opts?: { force?: boolean; interrupt?: boolean }) => {
      if ((!interviewerVoice && !opts?.force) || !text.trim()) return;
      playerRef.current?.speak(text, voiceIdRef.current, sessionIdRef.current, {
        interrupt: opts?.interrupt ?? true,
      });
    },
    [interviewerVoice]
  );

  const handleResumeUpload = async (file: File) => {
    setParsingResume(true);
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let binary = "";
      for (let i = 0; i < bytes.length; i++) {
        binary += String.fromCharCode(bytes[i]);
      }
      const contentB64 = btoa(binary);
      const res = await fetch("/api/video-coach/parse-resume", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionIdRef.current,
        },
        body: JSON.stringify({ filename: file.name, content_b64: contentB64 }),
      });
      const data = await res.json();
      if (data?.ok) {
        setResumeText(data.text || "");
        setResumeName(file.name);
      }
    } catch {
      // Ignore parse failure; user can still paste text.
    } finally {
      setParsingResume(false);
    }
  };

  const beginTurn = useCallback(
    async (question: string, followupFlag: boolean, idx: number) => {
      const token = ++turnTokenRef.current;
      setActiveQuestion(question);
      setIsFollowup(followupFlag);
      setTurnFeedback(null);
      setTurnDelivery(null);
      stopTimer();
      setSeconds(0);
      micRef.current?.setListening(false);

      // 1. Interviewer asks. The mic stays closed until the question has been spoken.
      if (mode === "adaptive" && interviewerVoice && question.trim()) {
        setTurnStage("asking");
        await playerRef.current?.speak(question, voiceIdRef.current, sessionIdRef.current, {
          interrupt: true,
        });
        if (token !== turnTokenRef.current || phaseRef.current !== "live") return;
      }

      // 2. Floor opens: the answer window starts now, not before the question.
      await fetch("/api/video-coach/turn-start", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionIdRef.current,
        },
        body: JSON.stringify({
          question,
          is_followup: followupFlag,
          turn_index: idx,
          segment:
            mode === "free"
              ? "Free practice"
              : followupFlag
                ? `Follow-up ${idx + 1}`
                : `Question ${idx + 1}`,
        }),
      }).catch(() => {});
      if (token !== turnTokenRef.current || phaseRef.current !== "live") return;
      micRef.current?.setListening(true);
      setTurnStage("answering");
      startTimer();
    },
    [mode, interviewerVoice, startTimer, stopTimer]
  );

  const beginInterview = async () => {
    if (starting) return;
    setStartError(null);
    setStarting(true);
    setSummary(null);
    setAudioState(null);
    lastSpokenCueIdRef.current = 0;
    playerRef.current?.stop();
    playerRef.current?.unlock();

    try {
      // Start browser microphone capture first so permissions are verified immediately.
      try {
        await micRef.current?.start({
          deviceId: selectedDevice || undefined,
          sessionId: sessionIdRef.current,
          onLevel: setMicLevel,
        });
        refreshBrowserMics();
      } catch (err) {
        const msg = err instanceof Error ? err.message : "";
        setStartError(
          msg && /permission|denied|notallowed/i.test(msg)
            ? "Please allow microphone access so we can hear your answers."
            : "Could not open your microphone. Check your browser audio settings and try again."
        );
        return;
      }

      let plannedQuestions = fallbackQuestions;
      if (mode === "adaptive") {
        const planRes = await fetch("/api/video-coach/interview-plan", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Session-Id": sessionIdRef.current,
          },
          body: JSON.stringify({
            role,
            resume_text: resumeText,
            count: 3,
            voice_id: voiceIdRef.current,
          }),
        });
        const planData = await planRes.json();
        if (planData?.offline) {
          micRef.current?.stop();
          setBridgeStatus("offline");
          setStartError("The interview service is offline. Start it on your computer, then retry.");
          return;
        }
        if (planData?.ok && Array.isArray(planData.questions) && planData.questions.length > 0) {
          plannedQuestions = planData.questions;
        }
      }

      const startRes = await fetch("/api/video-coach/session-start", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionIdRef.current,
        },
        body: JSON.stringify({
          audio_enabled: true,
          audio_mode: "browser",
          tts: voiceIdRef.current,
          interviewer_voice: interviewerVoice,
          spoken_delivery_cues: spokenDeliveryCues,
          cue_timing: cueTiming,
          video_enabled: cameraEnabled,
          segment: mode === "free" ? "Free practice" : "Question 1",
          context: role,
          resume_text: resumeText,
          auto_calibrate_frames: 12,
          observing: true,
        }),
      });
      const startData = await startRes.json();
      if (startData?.offline) {
        micRef.current?.stop();
        setBridgeStatus("offline");
        setStartError("The interview service is offline. Start it on your computer, then retry.");
        return;
      }
      if (startData?.audio && startData.audio.ok === false) {
        micRef.current?.stop();
        setStartError(startData.audio.error || "Could not start speech analysis.");
        return;
      }

      setQuestions(plannedQuestions);
      setQIndex(0);
      phaseRef.current = "live";
      setPhase("live");
      const firstQ =
        mode === "free"
          ? role.trim()
            ? `Walk me through your experience or pitch for ${role.trim()}.`
            : "Speak freely as if answering an interviewer — share your background or a recent project."
          : plannedQuestions[0];
      // Not awaited: the first question is spoken while the room is already live.
      void beginTurn(firstQ, false, 0);
    } catch {
      micRef.current?.stop();
      setStartError("Could not start the interview right now.");
    } finally {
      setStarting(false);
    }
  };

  const doneAnswering = async () => {
    if (turnStage !== "answering") return;
    turnTokenRef.current += 1;
    micRef.current?.setListening(false);
    stopTimer();
    playerRef.current?.stop();
    playerRef.current?.unlock();
    setTurnStage("evaluating");
    try {
      const res = await fetch("/api/video-coach/turn-finish", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionIdRef.current,
        },
        body: JSON.stringify({
          question: activeQuestion,
          is_followup: isFollowup,
          turn_index: qIndex,
        }),
      });
      const data = await res.json();
      if (data?.ok && data.feedback) {
        setTurnFeedback(data.feedback);
        setTurnDelivery(data.delivery || null);
        setTurnStage("feedback");
        if (interviewerVoice && data.feedback.spoken_response) {
          speakPrompt(data.feedback.spoken_response);
        }
        return;
      }
    } catch {
      // Fall back to cleanly offering retry / next question.
    }
    setTurnFeedback({
      headline: "Answer recorded",
      what_worked: "Your response was captured.",
      to_sharpen: "Click Next question to continue or Retry to tighten your delivery.",
      followup_question: "",
    });
    setTurnStage("feedback");
  };

  const finishAndDebrief = useCallback(async () => {
    if (finishing || phaseRef.current !== "live") return;
    turnTokenRef.current += 1;
    stopTimer();
    playerRef.current?.stop();
    micRef.current?.stop();
    setFinishing(true);
    try {
      const res = await fetch("/api/video-coach/session-end", {
        method: "POST",
        headers: { "X-Session-Id": sessionIdRef.current },
      });
      const data = await res.json();
      if (data?.ok) {
        const nextSummary: SessionSummary = {
          debrief: data.debrief ?? null,
          audio: data.audio ?? null,
          review: data.review ?? null,
        };
        setSummary(nextSummary);

        const entry: SavedDebrief = {
          id: `${Date.now()}`,
          createdAt: new Date().toISOString(),
          role: role.trim() || (mode === "free" ? "Free practice" : "Practice interview"),
          summary: nextSummary,
        };
        setSavedDebriefs((prev) => {
          const updated = [entry, ...prev].slice(0, MAX_SAVED_DEBRIEFS);
          persistHistory(updated);
          return updated;
        });
        setActiveSavedId(entry.id);
      }
    } catch {
      // Transition cleanly even if bridge stops responding.
    } finally {
      setFinishing(false);
      setPhase("review");
    }
  }, [finishing, mode, role, stopTimer]);

  useEffect(() => {
    const onEnd = () => {
      finishAndDebrief();
    };
    window.addEventListener("unpause:end-session", onEnd);
    return () => window.removeEventListener("unpause:end-session", onEnd);
  }, [finishAndDebrief]);

  const resetRoom = () => {
    turnTokenRef.current += 1;
    stopTimer();
    playerRef.current?.stop();
    micRef.current?.stop();
    setQIndex(0);
    setSeconds(0);
    setIsFollowup(false);
    setTurnFeedback(null);
    setTurnDelivery(null);
    setAudioState(null);
    setSummary(null);
    setActiveSavedId(null);
    setStartError(null);
    setPhase("setup");
  };

  const segmentLabel =
    phase === "live"
      ? mode === "free"
        ? "Free practice"
        : isFollowup
          ? `Follow-up ${qIndex + 1}`
          : `Question ${qIndex + 1}`
      : "Practice";

  const hasMoreQuestions = mode === "adaptive" && qIndex < questions.length - 1;
  const words = audioState?.transcript?.recent_words ?? [];
  const mic = audioState?.mic;
  const metrics = audioState?.metrics;
  const whisperCue = audioState?.latest_alert;
  const ttsActive = interviewerSpeaking || Boolean(mic?.gated_tts);
  const voiceLabel = voicePresets.find((v) => v.id === voiceId)?.label ?? "";
  const interviewerName =
    voiceId === "device" || !voiceLabel ? "Your interviewer" : voiceLabel.split("·")[0].trim();

  const activeSavedEntry = savedDebriefs.find((d) => d.id === activeSavedId);

  return (
    <div className="room room-v2">
      {/* Left column: serene camera + live spoken notes */}
      <div className="room-cam-col">
        <VideoCoachCamera
          sessionId={sessionId}
          phase={phase}
          segmentLabel={segmentLabel}
          enabled={cameraEnabled}
          interviewerSpeaking={ttsActive}
          interviewerName={interviewerName}
          candidateTurn={phase === "live" && turnStage === "answering" && !ttsActive}
          bridgeStatus={bridgeStatus}
          onBridgeOffline={() => setBridgeStatus("offline")}
          onRetryBridge={checkBridge}
        />

        <div className="room-script room-script-plain">
          <div className="room-script-titlebar">
            <span className="room-script-dot" />
            <span className="room-script-dot" />
            <span className="room-script-dot" />
            <span className="room-script-title">Live notes</span>
          </div>
          <div className="room-script-body">
            {words.length === 0 ? (
              <p className="rs-line">
                {phase === "live"
                  ? "Listening — your spoken words appear here as you answer."
                  : "Your spoken words appear here live so you can see what you actually said."}
              </p>
            ) : (
              <p className="rs-line current ac-transcript-flow">
                {words.map((w, idx) => (
                  <span
                    key={`${w.start_ms}-${idx}`}
                    className={w.disfluency ? "ac-word-filler" : undefined}
                  >
                    {w.word}{" "}
                  </span>
                ))}
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Right column: focused 1-on-1 conversation stage */}
      <div className="room-main-col">
        <div className="room-main-inner">
        <ol className="st-steps" aria-label="Interview progress">
          {ROOM_STEPS.map((step, i) => {
            const current = ROOM_STEPS.findIndex((x) => x.phase === phase);
            const state = i < current ? "done" : i === current ? "current" : "todo";
            return (
              <li
                key={step.phase}
                className={`st-step st-step-${state}`}
                aria-current={state === "current" ? "step" : undefined}
              >
                <span className="st-step-num">{i + 1}</span>
                {step.label}
              </li>
            );
          })}
        </ol>

        {phase === "setup" && (
          <div className="room-stage room-stage-plain">
            <h1 className="room-h1">
              Your <em>interview</em> room.
            </h1>
            <p className="lede">
              A spoken 1-on-1 mock interview with feedback after every answer.
            </p>

            <ol className="st-howto">
              <li>The interviewer asks a question out loud. Wait for them to finish.</li>
              <li>When you see <strong>Your turn</strong>, answer out loud.</li>
              <li>Press <strong>Done answering</strong> for quick feedback and a follow-up.</li>
              <li>After the last question, read your full debrief.</li>
            </ol>

            <div className="field" style={{ maxWidth: 460 }}>
              <label htmlFor="role-input">What are you interviewing for?</label>
              <input
                id="role-input"
                type="text"
                placeholder="e.g. Software engineer, Product manager, Thesis defense"
                value={role}
                onChange={(e) => setRole(e.target.value)}
              />
            </div>

            <div style={{ marginTop: 14 }}>
              <button
                type="button"
                className="st-text-btn"
                onClick={() => setResumeOpen((v) => !v)}
              >
                {resumeName
                  ? `Resume added: ${resumeName}`
                  : resumeOpen
                    ? "− Hide resume or job notes"
                    : "+ Add resume or job notes (optional)"}
              </button>

              {resumeOpen && (
                <div className="st-drawer">
                  <label className="st-upload-row">
                    <span>{parsingResume ? "Reading file…" : "Upload PDF or TXT"}</span>
                    <input
                      type="file"
                      accept=".pdf,.txt,.md"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) handleResumeUpload(f);
                      }}
                    />
                  </label>
                  <textarea
                    className="st-textarea"
                    rows={3}
                    placeholder="Or paste your resume highlights or job description here…"
                    value={resumeText}
                    onChange={(e) => setResumeText(e.target.value)}
                  />
                </div>
              )}
            </div>

            {bridgeStatus === "offline" && (
              <div className="st-offline-bar">
                <span>Interview service is offline right now.</span>
                <button type="button" className="st-text-btn" onClick={checkBridge}>
                  Retry
                </button>
              </div>
            )}

            {startError && <p className="ac-error">{startError}</p>}

            <div className="button-row" style={{ alignItems: "center" }}>
              <button
                type="button"
                className="btn btn-solid"
                onClick={beginInterview}
                disabled={starting || bridgeStatus !== "online"}
              >
                {starting
                  ? "Preparing your first question…"
                  : bridgeStatus === "offline"
                    ? "Waiting for connection…"
                    : "Begin interview"}
              </button>
              <button
                type="button"
                className="st-text-btn"
                onClick={() => setSettingsOpen((v) => !v)}
              >
                {settingsOpen ? "Hide settings" : "Settings"}
              </button>
            </div>

            {settingsOpen && (
              <div className="st-settings-box">
                <div className="ac-setup-grid" style={{ marginTop: 0 }}>
                  <div className="field" style={{ marginTop: 0 }}>
                    <label htmlFor="mic-select">Microphone</label>
                    <select
                      id="mic-select"
                      className="ac-select"
                      value={selectedDevice}
                      onChange={(e) => setSelectedDevice(e.target.value)}
                    >
                      <option value="">System default</option>
                      {devices.map((d) => (
                        <option key={d.deviceId} value={d.deviceId}>
                          {d.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field" style={{ marginTop: 0 }}>
                    <label htmlFor="voice-select">Interviewer voice</label>
                    <div className="st-voice-row">
                      <select
                        id="voice-select"
                        className="ac-select"
                        value={voiceId}
                        onChange={(e) => handleVoiceChange(e.target.value)}
                      >
                        {voicePresets.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.label}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        className="st-text-btn"
                        onClick={() => {
                          if (interviewerSpeaking) {
                            playerRef.current?.stop();
                          } else {
                            playerRef.current?.unlock();
                            speakPrompt(
                              "Hi, thanks for making time today. Let's jump right in.",
                              { force: true }
                            );
                          }
                        }}
                      >
                        {interviewerSpeaking ? "Stop" : "Test"}
                      </button>
                    </div>
                  </div>
                </div>

                <div className="field" style={{ marginTop: 14 }}>
                  <label>Format</label>
                  <div className="ac-toggle-row">
                    <button
                      type="button"
                      className={`vc-mode-pill${mode === "adaptive" ? " active" : ""}`}
                      onClick={() => setMode("adaptive")}
                    >
                      1-on-1 interview
                    </button>
                    <button
                      type="button"
                      className={`vc-mode-pill${mode === "free" ? " active" : ""}`}
                      onClick={() => setMode("free")}
                    >
                      Free practice
                    </button>
                  </div>
                </div>

                <div className="ac-setup-subrow" style={{ marginTop: 14 }}>
                  <button
                    type="button"
                    className={`vc-mode-pill${interviewerVoice ? " active" : ""}`}
                    onClick={() => setInterviewerVoice((v) => !v)}
                  >
                    Spoken voice: {interviewerVoice ? "On" : "Off"}
                  </button>
                  <button
                    type="button"
                    className={`vc-mode-pill${spokenDeliveryCues ? " active" : ""}`}
                    onClick={() => setSpokenDeliveryCues((v) => !v)}
                  >
                    Spoken delivery cues: {spokenDeliveryCues ? "On" : "Off"}
                  </button>
                  <button
                    type="button"
                    className={`vc-mode-pill${cameraEnabled ? " active" : ""}`}
                    onClick={() => setCameraEnabled((v) => !v)}
                  >
                    Camera: {cameraEnabled ? "On" : "Off"}
                  </button>
                </div>

                {spokenDeliveryCues && (
                  <div className="field" style={{ marginTop: 14 }}>
                    <label>Live cue timing</label>
                    <div className="ac-toggle-row">
                      <button
                        type="button"
                        className={`vc-mode-pill${cueTiming === "natural" ? " active" : ""}`}
                        onClick={() => handleCueTimingChange("natural")}
                      >
                        Natural pause
                      </button>
                      <button
                        type="button"
                        className={`vc-mode-pill${cueTiming === "immediate" ? " active" : ""}`}
                        onClick={() => handleCueTimingChange("immediate")}
                      >
                        Immediate interrupt
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}

            {savedDebriefs.length > 0 && (
              <p className="small-print" style={{ marginTop: 22 }}>
                Last session: {savedDebriefs[0].role} · {fmtDateLabel(savedDebriefs[0].createdAt)} ·{" "}
                <Link href="/history" className="st-text-btn">
                  See past debriefs
                </Link>
              </p>
            )}
          </div>
        )}

        {phase === "live" && (
          <div className="room-stage room-stage-plain">
            <div className="st-turn-bar">
              <span className="room-clock">
                {mode === "free"
                  ? "Free practice"
                  : isFollowup
                    ? `Follow-up · Question ${qIndex + 1}`
                    : `Question ${qIndex + 1} of ${questions.length}`}
                {" · "}
                <span>{fmt(seconds)}</span>
              </span>

              <div className="st-turn-links">
                {interviewerSpeaking && turnStage !== "asking" && (
                  <button
                    type="button"
                    className="st-text-btn"
                    onClick={() => playerRef.current?.stop()}
                  >
                    Skip voice
                  </button>
                )}
                {interviewerVoice && mode === "adaptive" && turnStage === "answering" && (
                  <button
                    type="button"
                    className="st-text-btn"
                    onClick={() => speakPrompt(activeQuestion)}
                  >
                    Replay question
                  </button>
                )}
                <button
                  type="button"
                  className="st-text-btn"
                  onClick={finishAndDebrief}
                  disabled={finishing}
                >
                  {finishing ? "Wrapping up…" : "End & debrief"}
                </button>
              </div>
            </div>

            <p className="room-question" style={{ marginTop: 18, marginBottom: 14 }}>
              {activeQuestion}
            </p>

            {turnStage === "asking" && (
              <>
                <p className="st-listening-line st-turn-cue st-turn-cue-wait">
                  <span className="st-turn-dot" aria-hidden="true" />
                  Interviewer is asking — your mic opens when they finish.
                </p>
                <div className="button-row">
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => playerRef.current?.stop()}
                  >
                    Skip — I&apos;m ready to answer
                  </button>
                </div>
              </>
            )}

            {turnStage === "answering" && (
              <>
                <p className={`st-listening-line st-turn-cue${ttsActive ? " st-turn-cue-wait" : " st-turn-cue-go"}`}>
                  <span className="st-turn-dot" aria-hidden="true" />
                  {ttsActive
                    ? "Interviewer is speaking — hold on…"
                    : mic?.is_speech
                      ? "Listening — take your time."
                      : "Your turn — answer out loud, then press Done."}
                  {!ttsActive && (
                    <span className="st-mic-meter" aria-hidden="true">
                      <span className="st-mic-track">
                        <span
                          className="st-mic-fill"
                          style={{ width: `${Math.max(4, Math.round(micLevel * 100))}%` }}
                        />
                      </span>
                    </span>
                  )}
                </p>

                {whisperCue && (
                  <div className="st-whisper-pill">
                    <span>{whisperCue.cue_text}</span>
                    {metrics?.has_sufficient_speech && metrics.pace.wpm > 0 && (
                      <small>{Math.round(metrics.pace.wpm)} wpm</small>
                    )}
                  </div>
                )}

                <div className="button-row">
                  <button type="button" className="btn btn-solid" onClick={doneAnswering}>
                    Done answering
                  </button>
                </div>
              </>
            )}

            {turnStage === "evaluating" && (
              <div className="st-feedback-card">
                <p className="lede" style={{ fontSize: 16 }}>
                  Reviewing your answer…
                </p>
              </div>
            )}

            {turnStage === "feedback" && turnFeedback && (
              <div className="st-feedback-card">
                <div className="st-feedback-head">
                  <strong>{turnFeedback.headline}</strong>
                  {turnDelivery && (
                    <span className="small-print">
                      {[
                        turnDelivery.wpm ? `${Math.round(turnDelivery.wpm)} wpm` : null,
                        turnDelivery.fillers_count > 0
                          ? `${turnDelivery.fillers_count} filler${turnDelivery.fillers_count === 1 ? "" : "s"}`
                          : null,
                        turnDelivery.eye_contact_pct !== null
                          ? `${turnDelivery.eye_contact_pct}% eye contact`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  )}
                </div>

                <FeedbackIssues
                  issues={
                    turnFeedback.issues && turnFeedback.issues.length > 0
                      ? turnFeedback.issues
                      : [{ quote: "", problem: "", fix: turnFeedback.to_sharpen }]
                  }
                />

                {!isFollowup && turnFeedback.followup_question && (
                  <div className="followup-card" style={{ marginTop: 14, padding: "14px 18px" }}>
                    <div className="fw-label">Interviewer follow-up</div>
                    <p style={{ fontSize: 15.5 }}>{turnFeedback.followup_question}</p>
                  </div>
                )}

                <div className="button-row" style={{ marginTop: 20 }}>
                  {turnFeedback.no_speech ? (
                    <button
                      type="button"
                      className="btn btn-solid"
                      onClick={() => beginTurn(activeQuestion, isFollowup, qIndex)}
                    >
                      Try that again
                    </button>
                  ) : !isFollowup && turnFeedback.followup_question ? (
                    <button
                      type="button"
                      className="btn btn-solid"
                      onClick={() => beginTurn(turnFeedback.followup_question, true, qIndex)}
                    >
                      Answer follow-up
                    </button>
                  ) : hasMoreQuestions ? (
                    <button
                      type="button"
                      className="btn btn-solid"
                      onClick={() => {
                        const next = qIndex + 1;
                        setQIndex(next);
                        beginTurn(questions[next], false, next);
                      }}
                    >
                      Next question
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-solid"
                      onClick={finishAndDebrief}
                      disabled={finishing}
                    >
                      {finishing ? "Writing debrief…" : "Finish & read debrief"}
                    </button>
                  )}

                  {!turnFeedback.no_speech && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => beginTurn(activeQuestion, isFollowup, qIndex)}
                    >
                      Try that again
                    </button>
                  )}

                  {(turnFeedback.no_speech || (!isFollowup && turnFeedback.followup_question)) &&
                    hasMoreQuestions && (
                      <button
                        type="button"
                        className="st-text-btn"
                        onClick={() => {
                          const next = qIndex + 1;
                          setQIndex(next);
                          beginTurn(questions[next], false, next);
                        }}
                      >
                        Skip to next question
                      </button>
                    )}

                  {interviewerVoice && turnFeedback.spoken_response && (
                    <button
                      type="button"
                      className="st-text-btn"
                      onClick={() =>
                        interviewerSpeaking
                          ? playerRef.current?.stop()
                          : speakPrompt(turnFeedback.spoken_response || "", { force: true })
                      }
                    >
                      {interviewerSpeaking ? "Mute feedback" : "Hear feedback"}
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {phase === "review" && (
          <div className="room-stage room-stage-plain">
            <div className="st-turn-bar">
              <span className="room-clock">
                Interview debrief
                {activeSavedEntry ? ` · ${fmtDateLabel(activeSavedEntry.createdAt)}` : ""}
              </span>
              <Link href="/history" className="st-text-btn">
                All past debriefs
              </Link>
            </div>

            <h1 className="room-h1">
              How it <em>landed.</em>
            </h1>

            <DebriefView summary={summary} fallbackTranscript={audioState?.transcript?.text || ""} />

            <div className="button-row">
              <button type="button" className="btn btn-solid" onClick={resetRoom}>
                Start another interview
              </button>
              <Link href="/dashboard" className="btn btn-ghost">
                Back to dashboard
              </Link>
            </div>
          </div>
        )}
        </div>
      </div>
    </div>
  );
}
