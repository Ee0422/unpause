import Link from "next/link";
import { Card, CtaBand, SectionHead } from "@/components/ui";

const steps = [
  {
    num: "01",
    title: "Detect, on your device",
    children:
      "While you answer, the coach measures pauses, volume, speed and filler words against your own baseline. All of it happens on your device. Raw audio never leaves it.",
  },
  {
    num: "02",
    title: "Analyse, only when it matters",
    children:
      "Nothing is analysed in real time as you speak. When a signal stands out, a short text snippet and a few numbers go to the model, and it looks for one cause.",
  },
  {
    num: "03",
    title: "Feedback, a second later",
    children:
      "One plain sentence names what broke and one move fixes it. No score, no percentages, no dashboard. If the evidence is thin, it says it doesn't know.",
  },
  {
    num: "04",
    title: "Retry the same question",
    children:
      "The same question comes back and you answer it again, at your own pace, with the cause in mind while it is still fresh. Your time on each attempt is recorded.",
  },
  {
    num: "05",
    title: "A follow-up built from your own words",
    children:
      "If the retry clears the flag, the coach asks a follow-up drawn from what you just said. The next question is yours, not a script.",
  },
];

const signals = [
  { title: "Long pauses", children: "Measured against your normal pause, not a generic threshold." },
  { title: "A voice that fades", children: "Volume dropping mid-answer, relative to how you started." },
  { title: "Sudden rushing", children: "A sharp change of pace, measured against your own speed." },
  { title: "Filler words", children: "Noted for context. Never scored, never counted against you." },
  { title: "Broken structure", children: "A story that never reaches what changed because of it." },
  { title: "Optional: your face", children: "Confidence drops read on-device, shown only to you." },
];

const goodFor = [
  "Job interviews, from screening rounds to final panels",
  "Thesis and viva defences",
  "Pitch Q&A and demo days",
  "Any high-pressure question you must answer out loud",
];

const notFor = [
  "Screening or evaluating other people",
  "Scoring anyone's accent, pace or fillers",
  "Certified training or formal assessment",
  "Anything commercial. It is free for a reason",
];

export default function HowItWorks() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
          <span className="eyebrow">How it works</span>
          <h1 style={{ margin: "28px 0 26px" }}>
            Detect, analyse, <em>feedback.</em>
          </h1>
          <p className="lede" style={{ margin: "0 auto" }}>
            One loop, two speeds, no interruption. Everything below happens inside a single
            answer.
          </p>
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="The loop"
            title={
              <>
                Five steps, <em>one answer.</em>
              </>
            }
          />
          <div className="card-grid">
            {steps.slice(0, 3).map((s) => (
              <Card key={s.num} num={s.num} title={s.title}>
                {s.children}
              </Card>
            ))}
          </div>
          <div className="card-grid" style={{ marginTop: 20 }}>
            {steps.slice(3).map((s) => (
              <Card key={s.num} num={s.num} title={s.title}>
                {s.children}
              </Card>
            ))}
          </div>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Optional video"
            title={
              <>
                The camera is <em>a mirror.</em>
              </>
            }
            lede="The video module is off by default. When it is on, your face and your live script sit side by side, and nothing the camera sees is stored or sent."
          />
          <div className="card-grid grid-two">
            <div className="card sweep-host" data-reveal>
              <div className="sweep" aria-hidden="true" />
              <div
                style={{
                  aspectRatio: "4 / 3",
                  background: "#1B1E24",
                  borderRadius: "var(--r-small)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "rgba(248,246,241,0.4)",
                  fontSize: 14,
                }}
              >
                Camera · mirrored, on your device
              </div>
            </div>
            <div
              className="live-script"
              data-reveal
              style={{ ["--d" as string]: "60ms" }}
            >
              <div style={{ fontSize: 12.5, fontWeight: 600, letterSpacing: "0.08em", textTransform: "uppercase", color: "rgba(248,246,241,0.45)", marginBottom: 14 }}>
                Live script
              </div>
              <div className="ls-line">
                <span className="ls-text">so the rollout went fine in the first two weeks</span>
                <span className="ls-time">0:07</span>
              </div>
              <div className="ls-line flagged">
                <span className="ls-text">and then, and then in march we, um</span>
                <span className="ls-time">0:14</span>
              </div>
              <div className="ls-line">
                <span className="ls-text">latency dropped by about forty percent</span>
                <span className="ls-time">0:19</span>
              </div>
              <div className="ls-verdict">
                <span className="ls-verdict-label">What broke</span>
                <span className="ls-verdict-tag">broken transition · 0:14</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Signals"
            title={
              <>
                Six signals, <em>your baseline.</em>
              </>
            }
            lede="Each one is measured against how you actually speak. None of them is a score."
          />
          <div className="card-grid">
            {signals.map((s, i) => (
              <Card key={s.title} num={`0${i + 1}`} title={s.title}>
                {s.children}
              </Card>
            ))}
          </div>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Two modes"
            title={
              <>
                Two modes, <em>one loop.</em>
              </>
            }
            lede="Spoken answers only, because interviews are spoken. The coach listens while you answer out loud and hears what a transcript loses."
          />
          <div className="card-grid grid-two">
            <Card title="The live script">
              "What you said, as you say it, beside your camera. It is the ground truth every
              diagnosis is built from."
            </Card>
            <Card title="Your own clock">
              "No fixed duration. Take the time you need on every answer; how long you actually
              spoke is recorded and shown back to you."
            </Card>
          </div>
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Fit"
            title={
              <>
                Good for, <em>not for.</em>
              </>
            }
          />
          <div className="card-grid grid-two">
            <Card title="Good for">
              <span style={{ display: "block" }}>
                {goodFor.map((g) => (
                  <span key={g} style={{ display: "flex", gap: 10, marginBottom: 8 }}>
                    <span className="tick">✓</span> {g}
                  </span>
                ))}
              </span>
            </Card>
            <Card title="Not for">
              <span style={{ display: "block" }}>
                {notFor.map((n) => (
                  <span key={n} style={{ display: "flex", gap: 10, marginBottom: 8 }}>
                    <span aria-hidden="true" style={{ color: "var(--clay)" }}>—</span> {n}
                  </span>
                ))}
              </span>
            </Card>
          </div>
        </div>
      </section>

      <CtaBand
        headline={
          <>
            The loop is yours to try, <em>at your own pace.</em>
          </>
        }
        sub="Free in full. No card. Detection runs on your device."
      />
    </>
  );
}
