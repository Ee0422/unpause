"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";

type Stage = "welcome" | "warmup" | "neverflag" | "answer" | "diagnosis" | "retry" | "gap";

const questions = [
  "Tell me about a project that didn't go the way you expected.",
  "Why do you want this role, in your own words?",
  "Describe a decision you made without all the information.",
];

const diagnosis = {
  tag: "A story that didn't land",
  quote: "so we had this big launch and, um, it was a really busy time for the team, and",
  line: "You described the work. You never said what changed because of it.",
  move: "End the story with one number or one outcome. What was different after the launch?",
  evidence: "long pause 1.8s · voice dropped to 71% · your normal pause is 0.5s",
  followup: "What would you say changed because of the launch? One number is enough.",
};

const neverFlagged = [
  "your accent",
  "your pace",
  "your pauses",
  "your fillers",
];

const warmupScript = [
  "I got up around seven, took the dog out, and then",
  "spent most of the morning reading through a spec",
  "before a lunch call with the design team.",
];

const answerScript = [
  "so we had this big launch and, um, it was a really busy time",
  "for the team, and we shipped the migration in march",
  "and it was fine, I think, overall",
];

function fmt(s: number) {
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, "0")}`;
}

function ElapsedClock({ seconds }: { seconds: number }) {
  return (
    <span className="room-clock">
      <span>{fmt(seconds)}</span> elapsed
    </span>
  );
}

export default function PracticeRoom() {
  const [stage, setStage] = useState<Stage>("welcome");
  const [qIndex, setQIndex] = useState(0);
  const [seconds, setSeconds] = useState(0);
  const [context, setContext] = useState("");
  const [timings, setTimings] = useState<{ label: string; seconds: number }[]>([]);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const stageRef = useRef<Stage>("welcome");

  stageRef.current = stage;

  const stopTimer = useCallback(() => {
    if (timer.current) {
      clearInterval(timer.current);
      timer.current = null;
    }
  }, []);

  const startTimer = useCallback(() => {
    stopTimer();
    setSeconds(0);
    timer.current = setInterval(() => {
      setSeconds((s) => s + 1);
    }, 1000);
  }, [stopTimer]);

  const finishSegment = useCallback((label: string) => {
    stopTimer();
    setTimings((t) => [...t, { label, seconds }]);
    setSeconds(0);
  }, [seconds, stopTimer]);

  useEffect(() => stopTimer, [stopTimer]);

  // The header's "End session" link navigates home; the room also listens for
  // the explicit end-session event so tests and future shells can trigger it.
  useEffect(() => {
    const onEnd = () => endSession();
    window.addEventListener("unpause:end-session", onEnd);
    return () => window.removeEventListener("unpause:end-session", onEnd);
  });

  const runWarmup = () => {
    setStage("warmup");
    startTimer();
  };

  const toNeverFlag = () => {
    finishSegment("Warm-up");
    setStage("neverflag");
  };

  const runAnswer = () => {
    setStage("answer");
    startTimer();
  };

  const toDiagnosis = () => {
    finishSegment(`Question ${qIndex + 1}`);
    setStage("diagnosis");
  };

  const runRetry = () => {
    setStage("retry");
    startTimer();
  };

  const toGap = () => {
    finishSegment(`Retry · Question ${qIndex + 1}`);
    setStage("gap");
  };

  const nextQuestion = () => {
    setQIndex((i) => Math.min(i + 1, 2));
    runAnswer();
  };

  const endSession = () => {
    stopTimer();
    if (stage === "answer" || stage === "retry" || stage === "warmup") {
      const label =
        stage === "warmup" ? "Warm-up" : stage === "retry" ? `Retry · Question ${qIndex + 1}` : `Question ${qIndex + 1}`;
      setTimings((t) => [...t, { label, seconds }]);
    }
    setStage("gap");
  };

  const inQuestion = stage === "answer" || stage === "retry";
  const activeScript = stage === "warmup" || stage === "neverflag" ? warmupScript : answerScript;

  return (
    <div className="room room-v2">
      {/* Camera column — 35% */}
      <div className="room-cam-col">
        <div className="room-camera room-camera-plain">
          <span className="room-camera-inner">Camera</span>
        </div>
        <div className="room-script room-script-plain">
          <div className="room-script-titlebar">
            <span className="room-script-dot" />
            <span className="room-script-dot" />
            <span className="room-script-dot" />
            <span className="room-script-title">Live script</span>
          </div>
          <div className="room-script-body">
            {activeScript.map((l, i, arr) => (
              <p key={i} className={`rs-line${i === arr.length - 1 ? " current" : ""}`}>
                {l}
              </p>
            ))}
          </div>
        </div>
      </div>

      {/* Question column — 50% */}
      <div className="room-main-col">
        {stage === "welcome" && (
          <div className="room-stage room-stage-plain">
            <span className="room-clock">Practice room</span>
            <h1 className="room-h1">
              Start with <em>the warm-up.</em>
            </h1>
            <p className="lede">
              The warm-up sets your baseline: your normal pause, your normal pace. Nothing in the
              warm-up is flagged. Take the time you need on every answer — Unpause records how long
              you actually speak.
            </p>
            <div className="field" style={{ maxWidth: 460 }}>
              <label htmlFor="ctx">Optional context</label>
              <input
                id="ctx"
                type="text"
                placeholder="e.g. final-round interview for a backend role"
                value={context}
                onChange={(e) => setContext(e.target.value)}
              />
            </div>
            <div className="button-row">
              <button className="btn btn-solid" onClick={runWarmup}>
                Start the warm-up
              </button>
            </div>
          </div>
        )}

        {stage === "warmup" && (
          <div className="room-stage room-stage-plain">
            <ElapsedClock seconds={seconds} />
            <h1 className="room-h1">
              Tell me what you did <em>yesterday.</em>
            </h1>
            <p className="lede">Take the time you need. Your pace is part of your baseline.</p>
            <div className="button-row">
              <button className="btn btn-solid" onClick={toNeverFlag}>
                I'm done
              </button>
            </div>
          </div>
        )}

        {stage === "neverflag" && (
          <div className="room-stage room-stage-plain">
            <span className="room-clock">Baseline set</span>
            <h1 className="room-h1">
              These are <em>never flagged.</em>
            </h1>
            <p className="lede">
              Measured against you means they are on the amnesty list. They are how you speak, not
              how well you speak.
            </p>
            <div className="never-flag">
              {neverFlagged.map((n) => (
                <span key={n} className="never-flag-item">
                  {n}
                </span>
              ))}
            </div>
            <div className="button-row">
              <button className="btn btn-solid" onClick={runAnswer}>
                Start question 1
              </button>
            </div>
          </div>
        )}

        {inQuestion && (
          <div className="room-stage room-stage-plain">
            <ElapsedClock seconds={seconds} />
            <p className="room-question">{questions[qIndex]}</p>
            <p className="lede" style={{ fontSize: 16 }}>
              {stage === "retry"
                ? "The same question again. Answer with the cause in mind, at your own pace."
                : "Take the time you need. Unpause records how long you actually speak."}
            </p>
            <div className="button-row">
              <button className="btn btn-solid" onClick={stage === "retry" ? toGap : toDiagnosis}>
                I'm done
              </button>
            </div>
          </div>
        )}

        {stage === "diagnosis" && (
          <div className="room-stage room-stage-plain">
            <span className="eyebrow">{diagnosis.tag}</span>
            <p className="serif-quote" style={{ margin: "20px 0 16px" }}>
              “{diagnosis.quote}”
            </p>
            <p className="pw-line" style={{ fontSize: 18 }}>
              {diagnosis.line}
            </p>
            <div className="pw-move">
              <strong style={{ color: "var(--ink)" }}>One move:</strong> {diagnosis.move}
            </div>
            <p className="small-print">{diagnosis.evidence}</p>
            <div className="followup-card">
              <div className="fw-label">Follow-up · clears the flag</div>
              <p style={{ fontSize: 15.5 }}>{diagnosis.followup}</p>
            </div>
            <div className="button-row">
              <button className="btn btn-solid" onClick={runRetry}>
                Retry this question
              </button>
            </div>
          </div>
        )}

        {stage === "gap" && (
          <div className="room-stage room-stage-plain">
            <span className="room-clock">Session summary</span>
            <h1 className="room-h1">
              Your answers, <em>your timing.</em>
            </h1>
            {timings.length > 0 && (
              <div style={{ marginTop: 10 }}>
                {timings.map((t, i) => (
                  <div
                    key={i}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      gap: 16,
                      padding: "14px 0",
                      borderBottom: "1px solid var(--hairline)",
                      fontSize: 15.5,
                    }}
                  >
                    <span>{t.label}</span>
                    <span style={{ color: "var(--teal)", fontWeight: 600, flex: "none" }}>
                      {fmt(t.seconds)}
                    </span>
                  </div>
                ))}
              </div>
            )}
            <div className="button-row">
              {qIndex < 2 ? (
                <button className="btn btn-solid" onClick={nextQuestion}>
                  Next question
                </button>
              ) : (
                <Link href="/" className="btn btn-ghost">
                  Leave the room
                </Link>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
