"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import VideoCoachCamera, { type PracticePhase } from "@/components/video-coach-camera";
import DebriefView, { FeedbackIssues } from "@/components/debrief-view";
import DeliveryDetailsDrawer from "@/components/delivery-details-drawer";
import {
  MAX_SAVED_DEBRIEFS,
  ROOM_EXIT_REQUEST_EVENT,
  ROOM_PHASE_EVENT,
  fetchCloudHistory,
  fmtDateLabel,
  isAuthConfigured,
  loadHistory,
  persistHistory,
  saveSessionToCloud,
  type AudioDeliveryDetails,
  type DebriefQuestionItem,
  type FeedbackIssue,
  type LiveCameraStats,
  type LiveMetricsSnapshot,
  type RoomExitRequestDetail,
  type SavedDebrief,
  type SessionScore,
  type SessionSummary,
} from "@/lib/debriefs";
import {
  BrowserMicStreamer,
  DEFAULT_VOICE_ID,
  UnifiedSpeechPlayer,
  VOICE_PRESETS,
  type SpeechProgress,
  type VoicePreset,
} from "@/lib/browser-audio";
import {
  consumeRetryQueue,
  getRecentAskedQuestions,
  isQuestionBookmarked,
  recordAskedQuestions,
  toggleQuestionBookmark,
} from "@/lib/questions";

type InterviewMode = "adaptive" | "free";
type InterviewFocus = "mixed" | "technical" | "behavioral";
type WhisperModelChoice = "base.en" | "small.en" | "tiny.en";
type LlmProviderChoice = "ilmu" | "gemini";
type TurnStage = "asking" | "answering" | "evaluating" | "feedback";
type CueTiming = "natural" | "immediate";
type PrepStep = "mic" | "plan" | "engine" | "voice" | "ready";

const PREP_TIPS = [
  "Take a breath before answering — a 2-second pause reads as confidence.",
  "Look toward the camera lens when landing your key point.",
  "Lead with the headline of your answer, then back it up with one concrete example.",
  "Speak at a steady conversational pace — clarity beats speed.",
];

const PREP_ORDER: Record<PrepStep, number> = {
  mic: 0,
  plan: 1,
  engine: 2,
  voice: 3,
  ready: 4,
};

const PREP_PCT: Record<PrepStep, number> = {
  mic: 20,
  plan: 48,
  engine: 76,
  voice: 92,
  ready: 100,
};

type WrapStep = "saving" | "scoring" | "writing" | "ready";

const WRAP_ORDER: Record<WrapStep, number> = {
  saving: 0,
  scoring: 1,
  writing: 2,
  ready: 3,
};

const WRAP_PCT: Record<WrapStep, number> = {
  saving: 26,
  scoring: 62,
  writing: 88,
  ready: 100,
};

const WRAP_STEPS: Array<{ id: Exclude<WrapStep, "ready">; label: string }> = [
  { id: "saving", label: "Saving your answers & transcript" },
  { id: "scoring", label: "Scoring pace, pauses & eye contact" },
  { id: "writing", label: "Writing your full debrief" },
];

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
  metrics: LiveMetricsSnapshot | null;
  session_score?: SessionScore | null;
  details?: AudioDeliveryDetails | null;
  camera?: LiveCameraStats | null;
  transcript: {
    text: string;
    recent_words: TranscriptWord[];
    turn_words?: TranscriptWord[];
    tentative_words?: TranscriptWord[];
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
const WHISPER_STORAGE_KEY = "unpause_whisper_model";
const LLM_PROVIDER_STORAGE_KEY = "unpause_llm_provider";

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

function estimateSyllables(word: string): number {
  const clean = word.toLowerCase().replace(/[^a-z0-9]/g, "");
  if (!clean) return 1;
  if (/^\d+$/.test(clean)) return Math.max(1, clean.length);
  const trimmedSilent = clean.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "");
  const groups = trimmedSilent.match(/[aeiouy]{1,2}/g);
  return Math.max(1, groups ? groups.length : Math.ceil(clean.length / 3));
}

function spokenWordCursor(
  text: string,
  state: SpeechProgress | null
): { phase: "loading" | "speaking" | "done"; activeWordIdx: number } {
  const trimmed = text.replace(/\s+/g, " ").trim();
  if (!trimmed || !state || state.text.replace(/\s+/g, " ").trim() !== trimmed) {
    return { phase: "done", activeWordIdx: -1 };
  }
  if (state.phase === "loading") {
    return { phase: "loading", activeWordIdx: -1 };
  }
  if (state.phase === "done" || !state.speaking) {
    return { phase: "done", activeWordIdx: -1 };
  }

  const rawWords = trimmed.split(" ");
  if (rawWords.length === 0) return { phase: "done", activeWordIdx: -1 };

  const wordSpans: Array<{ word: string; start: number; end: number; idx: number }> = [];
  let pos = 0;
  for (let i = 0; i < rawWords.length; i++) {
    const w = rawWords[i];
    wordSpans.push({ word: w, start: pos, end: pos + w.length, idx: i });
    pos += w.length + 1;
  }

  if (state.charIndex !== null) {
    for (const span of wordSpans) {
      if (state.charIndex <= span.end) {
        return { phase: "speaking", activeWordIdx: span.idx };
      }
    }
    return { phase: "speaking", activeWordIdx: wordSpans.length - 1 };
  }

  const segWords = wordSpans.filter(
    (w) => w.end > state.segmentStart && w.start < state.segmentEnd
  );
  const activePool = segWords.length > 0 ? segWords : wordSpans;
  const weights = activePool.map((span) => {
    const syl = estimateSyllables(span.word);
    const pause = /[.!?]["'”’)]*$/.test(span.word)
      ? 2.4
      : /[,;:—–-]["'”’)]*$/.test(span.word)
        ? 1.1
        : 0;
    return syl + pause + 0.35;
  });
  const total = weights.reduce((acc, v) => acc + v, 0);
  const target = Math.max(0, Math.min(1, state.segmentProgress)) * total;
  let cum = 0;
  for (let i = 0; i < weights.length; i++) {
    cum += weights[i];
    if (target <= cum) {
      return { phase: "speaking", activeWordIdx: activePool[i].idx };
    }
  }
  return { phase: "speaking", activeWordIdx: activePool[activePool.length - 1].idx };
}

export default function PracticeRoom() {
  const [sessionId, setSessionId] = useState("local");
  const [phase, setPhase] = useState<PracticePhase>("setup");
  const [mode, setMode] = useState<InterviewMode>("adaptive");
  const [focus, setFocus] = useState<InterviewFocus>("mixed");
  const [role, setRole] = useState("");
  const [retryQuestions, setRetryQuestions] = useState<string[] | null>(null);
  const [bookmarkedActive, setBookmarkedActive] = useState(false);
  const [resumeOpen, setResumeOpen] = useState(false);
  const [resumeText, setResumeText] = useState("");
  const [keyTerms, setKeyTerms] = useState("");
  const [resumeName, setResumeName] = useState<string | null>(null);
  const [parsingResume, setParsingResume] = useState(false);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [devices, setDevices] = useState<BrowserMicDevice[]>([]);
  const [selectedDevice, setSelectedDevice] = useState("");
  const [voicePresets, setVoicePresets] = useState<VoicePreset[]>(VOICE_PRESETS);
  const [voiceId, setVoiceId] = useState(DEFAULT_VOICE_ID);
  const [whisperModel, setWhisperModel] = useState<WhisperModelChoice>("base.en");
  const [llmProvider, setLlmProvider] = useState<LlmProviderChoice>("ilmu");
  const [availableProviders, setAvailableProviders] = useState<{ ilmu: boolean; gemini: boolean }>({
    ilmu: false,
    gemini: true,
  });
  const [interviewerVoice, setInterviewerVoice] = useState(true);
  const [spokenDeliveryCues, setSpokenDeliveryCues] = useState(true);
  const [cueTiming, setCueTiming] = useState<CueTiming>("natural");
  const [cameraEnabled, setCameraEnabled] = useState(true);

  const [bridgeStatus, setBridgeStatus] = useState<"checking" | "online" | "offline">("checking");
  const [starting, setStarting] = useState(false);
  const [prepStep, setPrepStep] = useState<PrepStep | null>(null);
  const [prepTipIndex, setPrepTipIndex] = useState(0);
  const [finishing, setFinishing] = useState(false);
  const [wrapStep, setWrapStep] = useState<WrapStep | null>(null);
  const [startError, setStartError] = useState<string | null>(null);

  const [questions, setQuestions] = useState<string[]>(fallbackQuestions);
  const [qIndex, setQIndex] = useState(0);
  const [isFollowup, setIsFollowup] = useState(false);
  const [followupIndex, setFollowupIndex] = useState(0);
  const [activeQuestion, setActiveQuestion] = useState(fallbackQuestions[0]);
  const [turnStage, setTurnStage] = useState<TurnStage>("answering");
  const [turnFeedback, setTurnFeedback] = useState<TurnFeedback | null>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [canRetrySave, setCanRetrySave] = useState(false);
  const [retryingSave, setRetryingSave] = useState(false);
  // Completed turns of the current session, posted to /api/sessions on finish.
  const completedTurnsRef = useRef<Array<Record<string, unknown>>>([]);
  const sessionStartRef = useRef<number>(0);
  const finishingRef = useRef(false);
  const audioStateRef = useRef<AudioStateResponse | null>(null);
  const pendingCloudSaveRef = useRef<{
    role: string;
    mode: "adaptive" | "free";
    voiceId: string;
    durationMs: number;
    turns: Array<Record<string, unknown>>;
    summary: SessionSummary;
    localId: string;
  } | null>(null);
  const [turnDelivery, setTurnDelivery] = useState<TurnDelivery | null>(null);
  const turnDeliveryRef = useRef<TurnDelivery | null>(null);

  const [seconds, setSeconds] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [interviewerSpeaking, setInterviewerSpeaking] = useState(false);
  const [audioState, setAudioState] = useState<AudioStateResponse | null>(null);
  const [summary, setSummary] = useState<SessionSummary | null>(null);
  const [savedDebriefs, setSavedDebriefs] = useState<SavedDebrief[]>([]);
  const [activeSavedId, setActiveSavedId] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [speechCaption, setSpeechCaption] = useState<SpeechProgress | null>(null);

  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const mountedRef = useRef(true);
  const liveNotesBodyRef = useRef<HTMLDivElement | null>(null);
  const liveNotesPinnedRef = useRef(true);
  const liveNotesAutoScrollingRef = useRef(false);
  const [liveNotesPinned, setLiveNotesPinned] = useState(true);
  const phaseRef = useRef<PracticePhase>("setup");
  const sessionIdRef = useRef(sessionId);
  const voiceIdRef = useRef(voiceId);
  const llmProviderRef = useRef<LlmProviderChoice>(llmProvider);
  const questionsRef = useRef<string[]>(questions);
  const micRef = useRef<BrowserMicStreamer | null>(null);
  const playerRef = useRef<UnifiedSpeechPlayer | null>(null);
  const lastSpokenCueIdRef = useRef(0);
  // Bumped whenever a turn starts or the session ends, so a question that is still
  // being spoken never opens the floor for a turn that has already been abandoned.
  const turnTokenRef = useRef(0);

  phaseRef.current = phase;
  sessionIdRef.current = sessionId;
  voiceIdRef.current = voiceId;
  llmProviderRef.current = llmProvider;
  questionsRef.current = questions;
  audioStateRef.current = audioState;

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
        if (h?.llm_providers && typeof h.llm_providers === "object") {
          setAvailableProviders({
            ilmu: Boolean(h.llm_providers.ilmu),
            gemini: Boolean(h.llm_providers.gemini),
          });
        }
        let hasSavedProvider = false;
        try {
          const savedProv = window.localStorage.getItem(LLM_PROVIDER_STORAGE_KEY);
          hasSavedProvider = savedProv === "ilmu" || savedProv === "gemini";
        } catch {}
        if (
          !hasSavedProvider &&
          (h?.default_llm_provider === "ilmu" || h?.default_llm_provider === "gemini")
        ) {
          setLlmProvider(h.default_llm_provider);
          llmProviderRef.current = h.default_llm_provider;
        }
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
    mountedRef.current = true;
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
      const savedWhisper = window.localStorage.getItem(WHISPER_STORAGE_KEY);
      if (savedWhisper === "base.en" || savedWhisper === "small.en" || savedWhisper === "tiny.en") {
        setWhisperModel(savedWhisper);
      }
      const savedProvider = window.localStorage.getItem(LLM_PROVIDER_STORAGE_KEY);
      if (savedProvider === "ilmu" || savedProvider === "gemini") {
        setLlmProvider(savedProvider);
        llmProviderRef.current = savedProvider;
      }
    } catch {}

    if (isAuthConfigured()) {
      void fetchCloudHistory().then((res) => {
        if (!mountedRef.current) return;
        if (res.status === "ok") {
          setSavedDebriefs(res.items);
        } else if (res.status === "unauthenticated" || res.status === "local_fallback") {
          setSavedDebriefs(loadHistory());
        }
      });
    } else {
      setSavedDebriefs(loadHistory());
    }

    const queued = consumeRetryQueue();
    if (queued && queued.questions.length > 0) {
      setRetryQuestions(queued.questions);
      setMode("adaptive");
      if (queued.role?.trim()) {
        setRole((prev) => (prev.trim() ? prev : queued.role!.trim()));
      }
    }

    const mic = new BrowserMicStreamer();
    micRef.current = mic;
    const player = new UnifiedSpeechPlayer(
      (playing) => {
        setInterviewerSpeaking(playing);
        mic.setTtsPlaying(playing);
      },
      (progress) => {
        setSpeechCaption(progress);
      }
    );
    playerRef.current = player;

    refreshBrowserMics();
    checkBridge();

    return () => {
      mountedRef.current = false;
      stopTimer();
      player.stop();
      mic.stop();
      if (phaseRef.current === "live" && !finishingRef.current) {
        fetch("/api/video-coach/session-end", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Session-Id": sessionIdRef.current,
          },
          body: JSON.stringify({ discard: true }),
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
    let inFlight = false;
    let reqSeq = 0;
    let appliedSeq = 0;
    const poll = async () => {
      if (inFlight) return;
      inFlight = true;
      const seq = ++reqSeq;
      try {
        const res = await fetch("/api/video-coach/audio-state", {
          cache: "no-store",
          headers: { "X-Session-Id": sessionIdRef.current },
        });
        const data: AudioStateResponse = await res.json();
        if (!cancelled && data?.ok && seq > appliedSeq) {
          appliedSeq = seq;
          setAudioState(data);
        }
      } catch {
        // Ignore transient poll errors.
      } finally {
        inFlight = false;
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
    if (phase !== "live") return;
    const queue = audioState?.spoken_cues_queue;
    if (!queue || queue.length === 0) return;
    const newest = queue[queue.length - 1];
    if (!newest || newest.id <= lastSpokenCueIdRef.current) return;
    if (turnStage !== "answering" || !spokenDeliveryCues) {
      // Advance past stale pre-turn / between-turn cue IDs so they never replay when answering starts.
      lastSpokenCueIdRef.current = newest.id;
      return;
    }
    lastSpokenCueIdRef.current = newest.id;
    playerRef.current?.speak(newest.text, voiceIdRef.current, sessionIdRef.current, {
      interrupt: cueTiming === "immediate",
    });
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

  const handleWhisperModelChange = (nextModel: WhisperModelChoice) => {
    setWhisperModel(nextModel);
    try {
      window.localStorage.setItem(WHISPER_STORAGE_KEY, nextModel);
    } catch {}
  };

  const handleLlmProviderChange = (nextProvider: LlmProviderChoice) => {
    setLlmProvider(nextProvider);
    llmProviderRef.current = nextProvider;
    try {
      window.localStorage.setItem(LLM_PROVIDER_STORAGE_KEY, nextProvider);
    } catch {}
  };

  const speakPrompt = useCallback(
    (
      text: string,
      opts?: { force?: boolean; interrupt?: boolean; pipelineSentences?: boolean }
    ): Promise<void> => {
      if ((!interviewerVoice && !opts?.force) || !text.trim()) {
        return Promise.resolve();
      }
      return (
        playerRef.current?.speak(text, voiceIdRef.current, sessionIdRef.current, {
          interrupt: opts?.interrupt ?? true,
          pipelineSentences: opts?.pipelineSentences,
        }) ?? Promise.resolve()
      );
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
    async (question: string, followupFlag: boolean, idx: number, fuIdx = 0) => {
      const token = ++turnTokenRef.current;
      const effectiveFuIdx = followupFlag ? fuIdx : 0;
      setActiveQuestion(question);
      setIsFollowup(followupFlag);
      setFollowupIndex(effectiveFuIdx);
      setTurnFeedback(null);
      setTurnDelivery(null);
      setSpeechCaption(null);
      setAudioState((prev) =>
        prev
          ? {
              ...prev,
              transcript: {
                ...prev.transcript,
                turn_words: [],
                tentative_words: [],
              },
            }
          : prev
      );
      stopTimer();
      setSeconds(0);
      micRef.current?.setListening(false);

      // 1. Interviewer asks. The mic stays closed until the question has been spoken.
      if ((mode === "adaptive" || followupFlag) && interviewerVoice && question.trim()) {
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
          followup_index: effectiveFuIdx,
          segment:
            mode === "free"
              ? followupFlag
                ? `Free practice · Follow-up ${effectiveFuIdx + 1}`
                : "Free practice · Opening pitch"
              : followupFlag
                ? `Follow-up ${idx + 1}`
                : `Question ${idx + 1}`,
        }),
      }).catch(() => {});
      if (token !== turnTokenRef.current || phaseRef.current !== "live") return;
      micRef.current?.setListening(true);
      setTurnStage("answering");
      startTimer();
      if (mode === "adaptive" && interviewerVoice && !followupFlag) {
        const nextQ = questionsRef.current[idx + 1];
        if (nextQ) {
          playerRef.current?.prefetch(nextQ, voiceIdRef.current, sessionIdRef.current);
        }
      }
    },
    [mode, interviewerVoice, startTimer, stopTimer]
  );

  const beginInterview = async () => {
    if (starting) return;
    setStartError(null);
    setSaveNotice(null);
    pendingCloudSaveRef.current = null;
    setCanRetrySave(false);
    setStarting(true);
    setPrepStep("mic");
    setPrepTipIndex((prev) => (prev + 1) % PREP_TIPS.length);
    setSummary(null);
    setAudioState(null);
    setDetailsOpen(false);
    setSpeechCaption(null);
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
        if (!mountedRef.current) {
          micRef.current?.stop();
          return;
        }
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

      const needsPlan = !(retryQuestions && retryQuestions.length > 0) && mode === "adaptive";
      let plannedQuestions = fallbackQuestions;
      if (retryQuestions && retryQuestions.length > 0) {
        plannedQuestions = retryQuestions;
        recordAskedQuestions(plannedQuestions, role);
      } else if (needsPlan) {
        setPrepStep("plan");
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
            focus,
            avoid_questions: getRecentAskedQuestions(),
            llm_provider: llmProviderRef.current,
          }),
        });
        if (!mountedRef.current) {
          micRef.current?.stop();
          return;
        }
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
        recordAskedQuestions(plannedQuestions, role);
      }

      const firstQ =
        mode === "free"
          ? role.trim()
            ? `Walk me through your experience or pitch for ${role.trim()}.`
            : "Speak freely as if answering an interviewer — share your background or a recent project."
          : plannedQuestions[0];

      const q1PrefetchPromise =
        mode === "adaptive" && interviewerVoice && firstQ && voiceIdRef.current !== "device"
          ? (playerRef.current?.prefetch(firstQ, voiceIdRef.current, sessionIdRef.current) ?? null)
          : null;

      setPrepStep("engine");
      const startRes = await fetch("/api/video-coach/session-start", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionIdRef.current,
        },
        body: JSON.stringify({
          mode,
          audio_enabled: true,
          audio_mode: "browser",
          tts: voiceIdRef.current,
          whisper_model: whisperModel,
          interviewer_voice: interviewerVoice,
          spoken_delivery_cues: spokenDeliveryCues,
          cue_timing: cueTiming,
          video_enabled: cameraEnabled,
          segment: mode === "free" ? "Free practice · Opening pitch" : "Question 1",
          context: role,
          resume_text: resumeText,
          key_terms: keyTerms,
          auto_calibrate_frames: 12,
          observing: true,
          llm_provider: llmProviderRef.current,
        }),
      });
      if (!mountedRef.current) {
        micRef.current?.stop();
        fetch("/api/video-coach/session-end", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Session-Id": sessionIdRef.current,
          },
          body: JSON.stringify({ discard: true }),
          keepalive: true,
        }).catch(() => {});
        return;
      }
      const startData = await startRes.json();
      if (startData?.offline) {
        micRef.current?.stop();
        setBridgeStatus("offline");
        setStartError("The interview service is offline. Start it on your computer, then retry.");
        return;
      }
      if (startData?.ok === false) {
        micRef.current?.stop();
        setStartError(startData.error || "Could not start your interview right now.");
        return;
      }
      if (startData?.audio && startData.audio.ok === false) {
        micRef.current?.stop();
        setStartError(startData.audio.error || "Could not start speech analysis.");
        return;
      }

      if (q1PrefetchPromise) {
        setPrepStep("voice");
        await Promise.race([
          q1PrefetchPromise,
          new Promise<void>((resolve) => setTimeout(resolve, 8000)),
        ]);
        if (!mountedRef.current) {
          micRef.current?.stop();
          fetch("/api/video-coach/session-end", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-Session-Id": sessionIdRef.current,
            },
            body: JSON.stringify({ discard: true }),
            keepalive: true,
          }).catch(() => {});
          return;
        }
      }

      setPrepStep("ready");
      await new Promise<void>((resolve) => setTimeout(resolve, 220));
      if (!mountedRef.current) {
        micRef.current?.stop();
        fetch("/api/video-coach/session-end", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Session-Id": sessionIdRef.current,
          },
          body: JSON.stringify({ discard: true }),
          keepalive: true,
        }).catch(() => {});
        return;
      }

      setQuestions(plannedQuestions);
      setQIndex(0);
      setFollowupIndex(0);
      completedTurnsRef.current = [];
      sessionStartRef.current = Date.now();
      phaseRef.current = "live";
      setPhase("live");
      setPrepStep(null);
      // Not awaited: the first question is spoken while the room is already live.
      void beginTurn(firstQ, false, 0, 0);
    } catch {
      micRef.current?.stop();
      setStartError("Could not start the interview right now.");
    } finally {
      setPrepStep(null);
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
          followup_index: isFollowup ? followupIndex : 0,
        }),
      });
      const data = await res.json();
      if (data?.ok && data.feedback) {
        setTurnFeedback(data.feedback);
        setTurnDelivery(data.delivery || null);
        turnDeliveryRef.current = data.delivery || null;
        setTurnStage("feedback");
        completedTurnsRef.current = [
          ...completedTurnsRef.current,
          {
            question: activeQuestion,
            // The bridge's turn-finish response carries the final, cleaned
            // transcript for this exact turn — use it over the polled state.
            answer_text: (data.answer_text || "").trim(),
            followup_question: data.feedback.followup_question || null,
            delivery: turnDeliveryRef.current ?? null,
            feedback: {
              headline: data.feedback.headline,
              what_worked: data.feedback.what_worked,
              to_sharpen: data.feedback.to_sharpen,
              issues: data.feedback.issues ?? [],
            },
          },
        ];
        const followupQ = data.feedback.followup_question;
        if (interviewerVoice && data.feedback.spoken_response) {
          void speakPrompt(data.feedback.spoken_response).then(() => {
            if (mountedRef.current && followupQ) {
              void playerRef.current?.prefetch(followupQ, voiceIdRef.current, sessionIdRef.current);
            }
          });
        } else if (interviewerVoice && followupQ) {
          void playerRef.current?.prefetch(followupQ, voiceIdRef.current, sessionIdRef.current);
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

  const finishSession = useCallback(
    async (opts?: { stayOnReview?: boolean }) => {
      const stayOnReview = opts?.stayOnReview ?? true;
      if (finishingRef.current || finishing || phaseRef.current !== "live") return;
      finishingRef.current = true;
      turnTokenRef.current += 1;
      stopTimer();
      playerRef.current?.stop();
      micRef.current?.stop();
      setFinishing(true);
      setSaveNotice(null);
      pendingCloudSaveRef.current = null;
      setCanRetrySave(false);
      setWrapStep("saving");
      const tScore = setTimeout(() => {
        if (mountedRef.current) setWrapStep("scoring");
      }, 900);
      const tWrite = setTimeout(() => {
        if (mountedRef.current) setWrapStep("writing");
      }, 2200);

      const buildFallbackSummaryFromTurns = (): SessionSummary | null => {
        const captured = completedTurnsRef.current;
        if (captured.length === 0) return null;
        const curAudio = audioStateRef.current;
        const perQuestion: DebriefQuestionItem[] = captured.map((c) => {
          const fb =
            c.feedback && typeof c.feedback === "object"
              ? (c.feedback as Record<string, unknown>)
              : {};
          return {
            question: String(c.question ?? ""),
            answer_text: typeof c.answer_text === "string" ? c.answer_text : "",
            followup_question:
              typeof c.followup_question === "string" ? c.followup_question : undefined,
            tags: [],
            issues: Array.isArray(fb.issues) ? (fb.issues as FeedbackIssue[]) : [],
            what_worked: typeof fb.what_worked === "string" ? fb.what_worked : "",
            what_was_missing: typeof fb.to_sharpen === "string" ? fb.to_sharpen : "",
            stronger_rewrite: "",
          };
        });
        return {
          debrief: {
            session_mode: mode,
            overall_impression:
              "Your answers were captured, though the interview service timed out while writing the full debrief.",
            strengths: [],
            priorities: [],
            per_question: perQuestion,
          },
          audio: curAudio
            ? {
                session_score: curAudio.session_score ?? null,
                latest_metrics: curAudio.metrics ?? null,
                details: curAudio.details ?? null,
                transcript_text: curAudio.transcript?.text,
                word_count: curAudio.transcript?.word_count,
              }
            : null,
          review: null,
        };
      };

      try {
        let nextSummary: SessionSummary | null = null;
        let sessionEndFailed = false;
        try {
          const res = await fetch("/api/video-coach/session-end", {
            method: "POST",
            headers: { "X-Session-Id": sessionIdRef.current },
          });
          const data = await res.json().catch(() => null);
          if (res.ok && data?.ok) {
            nextSummary = {
              debrief: data.debrief
                ? { ...data.debrief, session_mode: data.debrief.session_mode ?? mode }
                : null,
              audio: data.audio ?? null,
              review: data.review ?? null,
            };
          } else {
            sessionEndFailed = true;
            nextSummary = buildFallbackSummaryFromTurns();
          }
        } catch {
          sessionEndFailed = true;
          nextSummary = buildFallbackSummaryFromTurns();
        }
        clearTimeout(tScore);
        clearTimeout(tWrite);

        if (nextSummary) {
          setSummary(nextSummary);
          const sessionRole =
            role.trim() || (mode === "free" ? "Free practice" : "Practice interview");
          const durationMs =
            sessionStartRef.current > 0 ? Math.max(0, Date.now() - sessionStartRef.current) : 0;

          if (isAuthConfigured()) {
            // Signed in (or config present): persist to the database.
            // Prefer the backend debrief's per_question list so mid-answer End & debrief
            // turns, follow-ups, tags, and stronger rewrites are all preserved.
            const perQ = nextSummary.debrief?.per_question ?? [];
            const turnsToSave: Array<Record<string, unknown>> =
              perQ.length > 0
                ? perQ.map((qItem, idx) => {
                    const captured =
                      completedTurnsRef.current.find((c) => c.question === qItem.question) ??
                      completedTurnsRef.current[idx];
                    return {
                      question: qItem.question,
                      answer_text: qItem.answer_text ?? "",
                      followup_question: qItem.followup_question ?? null,
                      followup_answer: qItem.followup_answer ?? null,
                      followups: qItem.followups ?? [],
                      tags: qItem.tags ?? [],
                      delivery: (captured?.delivery as Record<string, unknown> | null) ?? null,
                      feedback: {
                        what_worked: qItem.what_worked ?? "",
                        what_was_missing: qItem.what_was_missing ?? "",
                        stronger_rewrite: qItem.stronger_rewrite ?? "",
                        issues: qItem.issues ?? [],
                      },
                    };
                  })
                : completedTurnsRef.current;

            const hasSummaryContent = Boolean(
              (typeof nextSummary.debrief?.overall_impression === "string" &&
                nextSummary.debrief.overall_impression.trim().length > 0) ||
                (typeof nextSummary.audio?.transcript_text === "string" &&
                  nextSummary.audio.transcript_text.trim().length > 0) ||
                nextSummary.audio?.session_score ||
                nextSummary.review
            );

            if (turnsToSave.length > 0 || hasSummaryContent) {
              const saveRes = await saveSessionToCloud(
                sessionRole,
                mode,
                voiceIdRef.current,
                durationMs,
                turnsToSave,
                nextSummary
              );
              if (saveRes.ok && saveRes.id) {
                const entry: SavedDebrief = {
                  id: saveRes.id,
                  createdAt: new Date().toISOString(),
                  role: sessionRole,
                  summary: nextSummary,
                };
                setSavedDebriefs((prev) => [entry, ...prev]);
                setActiveSavedId(entry.id);
                if (sessionEndFailed && mountedRef.current) {
                  setSaveNotice(
                    "Your answers were saved, though the full AI debrief timed out."
                  );
                }
              } else if (saveRes.unauthorized) {
                const entry: SavedDebrief = {
                  id: `${Date.now()}`,
                  createdAt: new Date().toISOString(),
                  role: sessionRole,
                  summary: nextSummary,
                };
                const updated = [entry, ...loadHistory()].slice(0, MAX_SAVED_DEBRIEFS);
                persistHistory(updated);
                setSavedDebriefs(updated);
                setActiveSavedId(entry.id);
                if (mountedRef.current) {
                  setSaveNotice(
                    "Saved in this browser · Sign in anytime to sync debriefs to your account."
                  );
                }
              } else if (saveRes.schemaUnavailable) {
                const entry: SavedDebrief = {
                  id: `${Date.now()}`,
                  createdAt: new Date().toISOString(),
                  role: sessionRole,
                  summary: nextSummary,
                };
                const updated = [entry, ...loadHistory()].slice(0, MAX_SAVED_DEBRIEFS);
                persistHistory(updated);
                setSavedDebriefs(updated);
                setActiveSavedId(entry.id);
                if (mountedRef.current) {
                  setSaveNotice(
                    sessionEndFailed
                      ? "Your answers were saved in this browser, though the full AI debrief timed out."
                      : "Saved in this browser."
                  );
                }
              } else {
                const localId = `local_${Date.now()}`;
                const backupEntry: SavedDebrief = {
                  id: localId,
                  createdAt: new Date().toISOString(),
                  role: sessionRole,
                  summary: nextSummary,
                };
                const updated = [backupEntry, ...loadHistory()].slice(0, MAX_SAVED_DEBRIEFS);
                persistHistory(updated);
                setSavedDebriefs((prev) => [backupEntry, ...prev]);
                setActiveSavedId(localId);
                pendingCloudSaveRef.current = {
                  role: sessionRole,
                  mode,
                  voiceId: voiceIdRef.current,
                  durationMs,
                  turns: turnsToSave,
                  summary: nextSummary,
                  localId,
                };
                if (mountedRef.current) {
                  setCanRetrySave(true);
                  setSaveNotice(
                    `${saveRes.error ?? "Could not save this session to your account."} A backup was saved in this browser.`
                  );
                }
              }
            } else if (mountedRef.current) {
              setSaveNotice("No spoken answers were recorded, so this session was not saved.");
            }
          } else {
            // Local mode without Supabase: preserve localStorage debrief history.
            const entry: SavedDebrief = {
              id: `${Date.now()}`,
              createdAt: new Date().toISOString(),
              role: sessionRole,
              summary: nextSummary,
            };
            setSavedDebriefs((prev) => {
              const updated = [entry, ...prev].slice(0, MAX_SAVED_DEBRIEFS);
              persistHistory(updated);
              return updated;
            });
            setActiveSavedId(entry.id);
            if (sessionEndFailed && mountedRef.current) {
              setSaveNotice(
                "Your answers were saved locally, though the full AI debrief timed out."
              );
            }
          }
        } else if (sessionEndFailed && mountedRef.current) {
          setSaveNotice(
            "The interview service did not respond in time, and no completed answers were available to save."
          );
        }

        if (stayOnReview && mountedRef.current) {
          setWrapStep("ready");
          await new Promise<void>((resolve) => setTimeout(resolve, 220));
        }
      } catch {
        // Transition cleanly even if bridge stops responding.
      } finally {
        clearTimeout(tScore);
        clearTimeout(tWrite);
        setWrapStep(null);
        setFinishing(false);
        finishingRef.current = false;
        if (stayOnReview) {
          phaseRef.current = "review";
          setPhase("review");
        } else {
          phaseRef.current = "setup";
          setPhase("setup");
        }
      }
    },
    [finishing, mode, role, stopTimer]
  );

  const retryCloudSave = useCallback(async () => {
    const pending = pendingCloudSaveRef.current;
    if (!pending || retryingSave) return;
    setRetryingSave(true);
    try {
      const saveRes = await saveSessionToCloud(
        pending.role,
        pending.mode,
        pending.voiceId,
        pending.durationMs,
        pending.turns,
        pending.summary
      );
      if (!mountedRef.current) return;
      if (saveRes.ok && saveRes.id) {
        const remainingLocal = loadHistory().filter((d) => d.id !== pending.localId);
        persistHistory(remainingLocal);
        pendingCloudSaveRef.current = null;
        setCanRetrySave(false);
        const cloudEntry: SavedDebrief = {
          id: saveRes.id,
          createdAt: new Date().toISOString(),
          role: pending.role,
          summary: pending.summary,
        };
        setSavedDebriefs((prev) => [
          cloudEntry,
          ...prev.filter((d) => d.id !== pending.localId),
        ]);
        setActiveSavedId(saveRes.id);
        setSaveNotice("Saved to your account.");
      } else {
        setSaveNotice(
          `${saveRes.error ?? "Could not save this session to your account."} Your backup is still saved in this browser.`
        );
      }
    } finally {
      if (mountedRef.current) {
        setRetryingSave(false);
      }
    }
  }, [retryingSave]);

  const finishAndDebrief = useCallback(() => {
    void finishSession({ stayOnReview: true });
  }, [finishSession]);

  useEffect(() => {
    const onEnd = () => {
      finishAndDebrief();
    };
    const onExitReq = async (ev: Event) => {
      const detail = (ev as CustomEvent<RoomExitRequestDetail>).detail;
      if (!detail) return;
      if (detail.action === "save") {
        await finishSession({ stayOnReview: false });
        detail.onDone();
        return;
      }
      turnTokenRef.current += 1;
      stopTimer();
      playerRef.current?.stop();
      micRef.current?.stop();
      phaseRef.current = "setup";
      setPhase("setup");
      await fetch("/api/video-coach/session-end", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": sessionIdRef.current,
        },
        body: JSON.stringify({ discard: true }),
      }).catch(() => {});
      detail.onDone();
    };
    window.addEventListener("unpause:end-session", onEnd);
    window.addEventListener(ROOM_EXIT_REQUEST_EVENT, onExitReq);
    return () => {
      window.removeEventListener("unpause:end-session", onEnd);
      window.removeEventListener(ROOM_EXIT_REQUEST_EVENT, onExitReq);
    };
  }, [finishAndDebrief, finishSession, stopTimer]);

  const resetRoom = () => {
    turnTokenRef.current += 1;
    stopTimer();
    playerRef.current?.stop();
    micRef.current?.stop();
    setQIndex(0);
    setSeconds(0);
    setIsFollowup(false);
    setFollowupIndex(0);
    setTurnFeedback(null);
    setTurnDelivery(null);
    setAudioState(null);
    setSummary(null);
    setActiveSavedId(null);
    setSaveNotice(null);
    pendingCloudSaveRef.current = null;
    setCanRetrySave(false);
    setStartError(null);
    setPrepStep(null);
    setWrapStep(null);
    setDetailsOpen(false);
    setSpeechCaption(null);
    setRetryQuestions(null);
    setPhase("setup");
  };

  useEffect(() => {
    setBookmarkedActive(isQuestionBookmarked(activeQuestion));
  }, [activeQuestion, phase]);

  const segmentLabel =
    phase === "live"
      ? mode === "free"
        ? isFollowup
          ? `Free practice · Follow-up ${followupIndex + 1}`
          : "Free practice · Opening pitch"
        : isFollowup
          ? `Follow-up ${qIndex + 1}`
          : `Question ${qIndex + 1}`
      : "Practice";

  const hasMoreQuestions = mode === "adaptive" && qIndex < questions.length - 1;
  const canAnswerFollowup =
    Boolean(turnFeedback && !turnFeedback.no_speech && turnFeedback.followup_question) &&
    (mode === "free" || !isFollowup);
  const nextFollowupIndex = isFollowup ? followupIndex + 1 : 0;
  const words =
    phase === "live"
      ? (audioState?.transcript?.turn_words ?? audioState?.transcript?.recent_words ?? [])
      : [];
  const tentativeWords =
    phase === "live" && turnStage === "answering"
      ? (audioState?.transcript?.tentative_words ?? [])
      : [];
  const hasLiveWords = words.length > 0 || tentativeWords.length > 0;
  const lastLiveWord = words.length > 0 ? words[words.length - 1] : null;
  const lastTentativeWord =
    tentativeWords.length > 0 ? tentativeWords[tentativeWords.length - 1] : null;
  const wordsChars = words.reduce((acc, w) => acc + w.word.length, 0);
  const tentativeChars = tentativeWords.reduce((acc, w) => acc + w.word.length, 0);
  const liveNotesSig = `${words.length}:${wordsChars}:${lastLiveWord?.start_ms ?? 0}:${lastLiveWord?.word ?? ""}|${tentativeWords.length}:${tentativeChars}:${lastTentativeWord?.start_ms ?? 0}:${lastTentativeWord?.word ?? ""}`;
  const mic = audioState?.mic;
  const metrics = audioState?.metrics;
  const liveWpm =
    metrics?.has_sufficient_speech && (metrics.pace?.wpm ?? 0) > 0
      ? Math.round(metrics.pace!.wpm)
      : null;
  const whisperCue = audioState?.latest_alert;
  const ttsActive = interviewerSpeaking || Boolean(mic?.gated_tts);
  const voiceLabel = voicePresets.find((v) => v.id === voiceId)?.label ?? "";
  const interviewerName =
    voiceId === "device" || !voiceLabel ? "Your interviewer" : voiceLabel.split("·")[0].trim();

  const waitingForVoice =
    turnStage === "asking" &&
    interviewerVoice &&
    (speechCaption === null || speechCaption.phase === "loading");

  const visiblePrepSteps: Array<{ id: Exclude<PrepStep, "ready">; label: string }> = [
    { id: "mic", label: "Checking microphone" },
    ...(mode === "adaptive" && !(retryQuestions && retryQuestions.length > 0)
      ? [{ id: "plan" as const, label: "Tailoring your questions" }]
      : []),
    { id: "engine", label: "Starting speech & presence coach" },
    ...(mode === "adaptive" && interviewerVoice && voiceId !== "device"
      ? [{ id: "voice" as const, label: `Bringing ${interviewerName} into the room` }]
      : []),
  ];

  const prepPct = prepStep ? PREP_PCT[prepStep] : 0;
  const prepSublabel =
    prepStep === "mic"
      ? "Checking your microphone…"
      : prepStep === "plan"
        ? "Tailoring questions for your interview…"
        : prepStep === "engine"
          ? "Starting speech & presence analysis…"
          : prepStep === "voice"
            ? `Bringing ${interviewerName} into the room…`
            : prepStep === "ready"
              ? "Entering your interview room…"
              : "";

  const wrapPct = wrapStep ? WRAP_PCT[wrapStep] : 0;
  const wrapSublabel =
    wrapStep === "saving"
      ? "Saving your answers & transcript…"
      : wrapStep === "scoring"
        ? "Scoring pace, pauses & eye contact…"
        : wrapStep === "writing"
          ? "Writing your full debrief…"
          : wrapStep === "ready"
            ? "Opening your debrief…"
            : "";

  const activeSavedEntry = savedDebriefs.find((d) => d.id === activeSavedId);
  const interviewStage: "opening" | "middle" | "closing" =
    phase !== "live"
      ? "opening"
      : qIndex === 0 && !isFollowup && (turnStage === "asking" || (turnStage === "answering" && seconds < 12))
        ? "opening"
        : mode === "adaptive" &&
            !hasMoreQuestions &&
            (isFollowup || turnStage === "feedback" || (turnStage === "answering" && seconds >= 20))
          ? "closing"
          : "middle";

  const handleLiveNotesScroll = useCallback(() => {
    if (liveNotesAutoScrollingRef.current) return;
    const el = liveNotesBodyRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 56;
    liveNotesPinnedRef.current = atBottom;
    setLiveNotesPinned(atBottom);
  }, []);

  const jumpToLatestNotes = useCallback(() => {
    liveNotesPinnedRef.current = true;
    setLiveNotesPinned(true);
    const el = liveNotesBodyRef.current;
    if (el) {
      liveNotesAutoScrollingRef.current = true;
      el.scrollTop = el.scrollHeight;
      requestAnimationFrame(() => {
        liveNotesAutoScrollingRef.current = false;
      });
    }
  }, []);

  useEffect(() => {
    liveNotesPinnedRef.current = true;
    setLiveNotesPinned(true);
  }, [activeQuestion, phase]);

  useEffect(() => {
    const el = liveNotesBodyRef.current;
    if (!el || !liveNotesPinnedRef.current) return;
    let raf2 = 0;
    const raf1 = requestAnimationFrame(() => {
      liveNotesAutoScrollingRef.current = true;
      el.scrollTop = el.scrollHeight;
      raf2 = requestAnimationFrame(() => {
        liveNotesAutoScrollingRef.current = false;
      });
    });
    return () => {
      cancelAnimationFrame(raf1);
      if (raf2) cancelAnimationFrame(raf2);
      liveNotesAutoScrollingRef.current = false;
    };
  }, [liveNotesSig, activeQuestion, phase]);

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
          interviewStage={interviewStage}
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
            {phase === "live" && hasLiveWords && !liveNotesPinned && (
              <button type="button" className="room-script-jump" onClick={jumpToLatestNotes}>
                ↓ Latest
              </button>
            )}
            {phase === "live" && <span className="room-script-meta">{segmentLabel}</span>}
          </div>
          <div
            className="room-script-body"
            ref={liveNotesBodyRef}
            onScroll={handleLiveNotesScroll}
          >
            {!hasLiveWords ? (
              <p className="rs-line">
                {phase === "live"
                  ? "Listening — your spoken words for this question appear here."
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
                {tentativeWords.map((w, idx) => (
                  <span key={`t-${w.start_ms}-${idx}`} className="ac-word-tentative">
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

        {phase === "setup" &&
          (starting && prepStep !== null ? (
            <div className="room-stage room-stage-plain room-prep" role="status" aria-live="polite">
              <p className="room-prep-eyebrow">Preparing your session</p>
              <h1 className="room-h1">
                Setting up your <em>room</em>.
              </h1>
              <p className="lede">{prepSublabel}</p>

              <div className="room-prep-bar-wrap">
                <div
                  className="room-prep-bar"
                  role="progressbar"
                  aria-valuenow={prepPct}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <div className="room-prep-fill" style={{ width: `${prepPct}%` }} />
                </div>
                <span className="room-prep-pct">{prepPct}%</span>
              </div>

              <ol className="room-prep-steps">
                {visiblePrepSteps.map((step) => {
                  const rank = PREP_ORDER[step.id];
                  const activeRank = PREP_ORDER[prepStep];
                  const state = rank < activeRank ? "done" : rank === activeRank ? "active" : "pending";
                  return (
                    <li key={step.id} className={`room-prep-step is-${state}`}>
                      <span className="room-prep-icon" aria-hidden="true">
                        {state === "done" ? (
                          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                            <path
                              d="M2.2 6.3 4.8 8.9 9.8 3.3"
                              stroke="currentColor"
                              strokeWidth="1.7"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          </svg>
                        ) : (
                          <span className="room-prep-dot" />
                        )}
                      </span>
                      <span>{step.label}</span>
                    </li>
                  );
                })}
              </ol>

              <div className="room-prep-tip">
                <span className="room-prep-tip-label">Quick tip</span>
                <p>{PREP_TIPS[prepTipIndex]}</p>
              </div>
            </div>
          ) : (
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

            {retryQuestions && retryQuestions.length > 0 ? (
              <div className="st-retry-banner">
                <div className="st-retry-head">
                  <span>
                    {retryQuestions.length === 1
                      ? "1-question retry drill"
                      : `Custom retry set · ${retryQuestions.length} questions`}
                  </span>
                  <button
                    type="button"
                    className="st-text-btn"
                    onClick={() => setRetryQuestions(null)}
                  >
                    Clear
                  </button>
                </div>
                <ol className="st-retry-list">
                  {retryQuestions.map((q, idx) => (
                    <li key={idx}>{q}</li>
                  ))}
                </ol>
              </div>
            ) : (
              mode === "adaptive" && (
                <div className="field st-focus-field">
                  <label>Interview focus</label>
                  <div className="ac-toggle-row st-focus-row">
                    {(
                      [
                        { id: "mixed", label: "Mixed" },
                        { id: "technical", label: "Technical" },
                        { id: "behavioral", label: "Behavioral" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        className={`vc-mode-pill${focus === opt.id ? " active" : ""}`}
                        onClick={() => setFocus(opt.id)}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              )
            )}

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
                  <div className="field" style={{ marginTop: 10 }}>
                    <label htmlFor="key-terms-input">Key technical terms (optional)</label>
                    <input
                      id="key-terms-input"
                      type="text"
                      placeholder="e.g. H-bridge, STM32, Kubernetes, PyTorch"
                      value={keyTerms}
                      onChange={(e) => setKeyTerms(e.target.value)}
                    />
                  </div>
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
                    : retryQuestions && retryQuestions.length > 0
                      ? "Begin retry"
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
                  <label htmlFor="whisper-select">Speech recognition</label>
                  <select
                    id="whisper-select"
                    className="ac-select"
                    value={whisperModel}
                    onChange={(e) => handleWhisperModelChange(e.target.value as WhisperModelChoice)}
                  >
                    <option value="base.en">Balanced (base.en · default)</option>
                    <option value="small.en">High accuracy (small.en · slower first load)</option>
                    <option value="tiny.en">Fast (tiny.en · lightest)</option>
                  </select>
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

                <div className="field" style={{ marginTop: 14 }}>
                  <label>AI coach</label>
                  <div className="ac-toggle-row">
                    <button
                      type="button"
                      className={`vc-mode-pill${llmProvider === "ilmu" ? " active" : ""}`}
                      onClick={() => handleLlmProviderChange("ilmu")}
                    >
                      ILMU (YTL AI)
                    </button>
                    <button
                      type="button"
                      className={`vc-mode-pill${llmProvider === "gemini" ? " active" : ""}`}
                      onClick={() => handleLlmProviderChange("gemini")}
                    >
                      Gemini
                    </button>
                  </div>
                  <p className="small-print" style={{ marginTop: 6 }}>
                    {llmProvider === "ilmu"
                      ? availableProviders.ilmu
                        ? "YTL AI Labs ILMU · switches automatically if busy."
                        : "Currently using Google Gemini."
                      : availableProviders.ilmu
                        ? "Google Gemini · switches automatically if busy."
                        : "Google Gemini."}
                  </p>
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
          ))}

        {phase === "live" &&
          (finishing && wrapStep !== null ? (
            <div className="room-stage room-stage-plain room-prep" role="status" aria-live="polite">
              <p className="room-prep-eyebrow">Wrapping up</p>
              <h1 className="room-h1">
                Building your <em>debrief</em>.
              </h1>
              <p className="lede">{wrapSublabel}</p>

              <div className="room-prep-bar-wrap">
                <div
                  className="room-prep-bar"
                  role="progressbar"
                  aria-valuenow={wrapPct}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <div className="room-prep-fill" style={{ width: `${wrapPct}%` }} />
                </div>
                <span className="room-prep-pct">{wrapPct}%</span>
              </div>

              <ol className="room-prep-steps">
                {WRAP_STEPS.map((step) => {
                  const rank = WRAP_ORDER[step.id];
                  const activeRank = WRAP_ORDER[wrapStep];
                  const state = rank < activeRank ? "done" : rank === activeRank ? "active" : "pending";
                  return (
                    <li key={step.id} className={`room-prep-step is-${state}`}>
                      <span className="room-prep-icon" aria-hidden="true">
                        {state === "done" ? (
                          <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                            <path
                              d="M2.2 6.3 4.8 8.9 9.8 3.3"
                              stroke="currentColor"
                              strokeWidth="1.7"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          </svg>
                        ) : (
                          <span className="room-prep-dot" />
                        )}
                      </span>
                      <span>{step.label}</span>
                    </li>
                  );
                })}
              </ol>
            </div>
          ) : (
            <div className="room-stage room-stage-plain">
            <div className="st-turn-bar">
              <span className="room-clock">
                {mode === "free"
                  ? isFollowup
                    ? `Free practice · Follow-up ${followupIndex + 1}`
                    : "Free practice · Opening pitch"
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
                {interviewerVoice && (mode === "adaptive" || isFollowup) && turnStage === "answering" && (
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
                  {liveWpm !== null && <span className="dd-trigger-stat">{liveWpm}</span>}
                </button>
              </div>
            </div>

            <div className="room-question-slot">
              {waitingForVoice ? (
                <div className="room-q-preparing" role="status" aria-live="polite">
                  <div className="room-q-preparing-head">
                    <span className="room-q-wave" aria-hidden="true">
                      <i />
                      <i />
                      <i />
                    </span>
                    <span>{interviewerName} is about to ask…</span>
                  </div>
                  <div className="room-q-skel room-q-skel-1" aria-hidden="true" />
                  <div className="room-q-skel room-q-skel-2" aria-hidden="true" />
                </div>
              ) : (
                <p
                  key={`${qIndex}-${followupIndex}-${activeQuestion}`}
                  className="room-question room-question-reveal"
                >
                  {activeQuestion}
                </p>
              )}
            </div>

            {turnStage === "asking" && (
              <>
                <p className="st-listening-line st-turn-cue st-turn-cue-wait">
                  <span className="st-turn-dot" aria-hidden="true" />
                  {speechCaption?.phase === "loading"
                    ? "Preparing interviewer voice…"
                    : "Interviewer is asking — your mic opens when they finish."}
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
                    {liveWpm !== null && <small>{liveWpm} wpm</small>}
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
              <div className="st-feedback-card" role="status" aria-live="polite">
                <div className="room-q-preparing">
                  <div className="room-q-preparing-head">
                    <span className="room-q-wave" aria-hidden="true">
                      <i />
                      <i />
                      <i />
                    </span>
                    <span>Reviewing your answer…</span>
                  </div>
                  <div className="room-q-skel room-q-skel-1" aria-hidden="true" />
                  <div className="room-q-skel room-q-skel-2" aria-hidden="true" />
                </div>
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

                {turnFeedback.spoken_response && (() => {
                  const captionText = turnFeedback.spoken_response.replace(/\s+/g, " ").trim();
                  const captionWords = captionText ? captionText.split(" ") : [];
                  const cursor = spokenWordCursor(captionText, speechCaption);
                  const isCaptionLoading = cursor.phase === "loading";
                  const isCaptionSpeaking = cursor.phase === "speaking" && cursor.activeWordIdx >= 0;
                  const statusLabel = isCaptionLoading
                    ? "Loading voice…"
                    : isCaptionSpeaking
                      ? "Speaking"
                      : "Summary";
                  return (
                    <div
                      className={`st-caption-bar${isCaptionSpeaking ? " speaking" : isCaptionLoading ? " loading" : ""}`}
                      aria-live="polite"
                    >
                      <div className="st-caption-head">
                        <span className="st-caption-dot" aria-hidden="true" />
                        <span>
                          {interviewerName} · {statusLabel}
                        </span>
                      </div>
                      <p className="st-caption-text">
                        {captionWords.map((word, idx) => {
                          const cls = isCaptionLoading
                            ? "st-cap-pending"
                            : !isCaptionSpeaking
                              ? "st-cap-spoken"
                              : idx < cursor.activeWordIdx
                                ? "st-cap-spoken"
                                : idx === cursor.activeWordIdx
                                  ? "st-cap-active"
                                  : "st-cap-pending";
                          return (
                            <span key={idx} className={cls}>
                              {word}{" "}
                            </span>
                          );
                        })}
                      </p>
                    </div>
                  );
                })()}

                <FeedbackIssues
                  issues={
                    turnFeedback.issues && turnFeedback.issues.length > 0
                      ? turnFeedback.issues
                      : [{ quote: "", problem: "", fix: turnFeedback.to_sharpen }]
                  }
                />

                {canAnswerFollowup && (
                  <div className="followup-card" style={{ marginTop: 14, padding: "14px 18px" }}>
                    <div className="fw-label">
                      {mode === "free" ? `Follow-up ${nextFollowupIndex + 1}` : "Interviewer follow-up"}
                    </div>
                    <p style={{ fontSize: 15.5 }}>{turnFeedback.followup_question}</p>
                  </div>
                )}

                <div className="button-row" style={{ marginTop: 20 }}>
                  {turnFeedback.no_speech ? (
                    <button
                      type="button"
                      className="btn btn-solid"
                      onClick={() => beginTurn(activeQuestion, isFollowup, qIndex, followupIndex)}
                    >
                      Try that again
                    </button>
                  ) : canAnswerFollowup ? (
                    <button
                      type="button"
                      className="btn btn-solid"
                      onClick={() =>
                        beginTurn(turnFeedback.followup_question, true, qIndex, nextFollowupIndex)
                      }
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
                        beginTurn(questions[next], false, next, 0);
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
                      onClick={() => beginTurn(activeQuestion, isFollowup, qIndex, followupIndex)}
                    >
                      Try that again
                    </button>
                  )}

                  {mode === "free" && (turnFeedback.no_speech || canAnswerFollowup) && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={finishAndDebrief}
                      disabled={finishing}
                    >
                      {finishing ? "Writing debrief…" : "Finish & read debrief"}
                    </button>
                  )}

                  {(turnFeedback.no_speech || canAnswerFollowup) && hasMoreQuestions && (
                    <button
                      type="button"
                      className="st-text-btn"
                      onClick={() => {
                        const next = qIndex + 1;
                        setQIndex(next);
                        beginTurn(questions[next], false, next, 0);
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
                          : speakPrompt(turnFeedback.spoken_response || "", {
                              force: true,
                            })
                      }
                    >
                      {interviewerSpeaking ? "Mute feedback" : "Hear feedback"}
                    </button>
                  )}

                  {activeQuestion.trim() && (
                    <button
                      type="button"
                      className={`qb-star${bookmarkedActive ? " active" : ""}`}
                      onClick={() => {
                        toggleQuestionBookmark(activeQuestion, role);
                        setBookmarkedActive(isQuestionBookmarked(activeQuestion));
                      }}
                      aria-pressed={bookmarkedActive}
                    >
                      {bookmarkedActive ? "★ Saved to retry" : "☆ Save to retry"}
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
          ))}

        {phase === "review" && (
          <div className="room-stage room-stage-plain">
            {saveNotice && (
              <p className="small-print save-notice" role="status">
                {saveNotice}
                {canRetrySave && (
                  <>
                    {" "}
                    <button
                      type="button"
                      className="st-text-btn"
                      onClick={retryCloudSave}
                      disabled={retryingSave}
                    >
                      {retryingSave ? "Retrying…" : "Retry save"}
                    </button>
                  </>
                )}
              </p>
            )}
            <div className="st-turn-bar">
              <span className="room-clock">
                Interview debrief
                {activeSavedEntry ? ` · ${fmtDateLabel(activeSavedEntry.createdAt)}` : ""}
              </span>
              <div className="st-turn-links">
                <Link href="/history" className="st-text-btn">
                  All past debriefs
                </Link>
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

      <DeliveryDetailsDrawer
        open={detailsOpen && (phase === "live" || phase === "review")}
        onClose={() => setDetailsOpen(false)}
        mode={phase === "review" ? "debrief" : "live"}
        subtitle={
          phase === "review"
            ? activeSavedEntry
              ? `${activeSavedEntry.role} · ${fmtDateLabel(activeSavedEntry.createdAt)}`
              : role.trim() || "Session debrief"
            : segmentLabel
        }
        details={phase === "review" ? summary?.audio?.details : audioState?.details}
        sessionScore={phase === "review" ? summary?.audio?.session_score : audioState?.session_score}
        latestMetrics={phase === "review" ? summary?.audio?.latest_metrics : audioState?.metrics}
        camera={
          phase === "review"
            ? summary?.review
              ? {
                  enabled: true,
                  eye_contact_pct: summary.review.stats.eye_contact_pct,
                  composed_pct: summary.review.stats.composed_pct,
                }
              : null
            : audioState?.camera
        }
      />
    </div>
  );
}
