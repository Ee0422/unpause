import Link from "next/link";
import { Card, CtaBand, SectionHead } from "@/components/ui";

const steps = [
  {
    num: "01",
    title: "Set your role and format",
    children:
      "Type the role you are preparing for, optionally add resume notes or key terms, and pick either a 1-on-1 interview or open Free practice.",
  },
  {
    num: "02",
    title: "Answer out loud with live notes",
    children:
      "Your interviewer asks each question out loud. As you speak, your words appear in Live notes and gentle delivery checks track your pace and pauses.",
  },
  {
    num: "03",
    title: "Stay steady on camera (optional)",
    children:
      "Your camera checks eye contact and facial tension right in your browser. Hide your self-view if it distracts you, or switch the camera off anytime.",
  },
  {
    num: "04",
    title: "Instant feedback, retry, or follow-up",
    children:
      "Right after each answer, see what landed well and what to sharpen. Retry the same question or answer a follow-up built from your own words.",
  },
  {
    num: "05",
    title: "Review your full debrief",
    children:
      "At the end, read an overall summary, stronger ways to phrase your answers, and optional delivery details — saved privately to your account.",
  },
];

const signals = [
  { title: "Long pauses", children: "Notices when you freeze mid-thought so you know where to add a clear bridge." },
  { title: "A voice that fades", children: "Notices when your volume trails off at the end of a key point." },
  { title: "Sudden rushing", children: "Spots when you speed through an uncomfortable part of your story." },
  { title: "Filler words", children: "Highlighted gently in your live notes so you can spot patterns and pause instead." },
  { title: "Broken structure", children: "Finds answers that describe the work without landing the outcome." },
  { title: "Optional: your face", children: "Live eye-contact and tension cues checked in your browser, shown only to you." },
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
            lede="The camera is optional and can be turned off anytime in Settings (or click Hide me to remove your self-view). Nothing the camera sees is ever recorded or stored."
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
                Two ways to practise, <em>one calm loop.</em>
              </>
            }
            lede="Choose a structured 1-on-1 interview or open-ended free practice — both give spoken follow-ups and a full debrief."
          />
          <div className="card-grid grid-two">
            <Card title="1-on-1 interview">
              Tailored questions built around your role and optional resume, with spoken follow-ups
              that dig into what you just said.
            </Card>
            <Card title="Free practice">
              Start with an open pitch or story on your own terms, then answer progressive
              follow-up questions based on your response.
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
                  <span key={g} className="card-line">
                    <span className="tick">✓</span> <span>{g}</span>
                  </span>
                ))}
              </span>
            </Card>
            <Card title="Not for">
              <span style={{ display: "block" }}>
                {notFor.map((n) => (
                  <span key={n} className="card-line">
                    <span aria-hidden="true" style={{ color: "var(--clay)" }}>—</span> <span>{n}</span>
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
        sub="Free in full. No card. Your voice and video are never recorded."
      />
    </>
  );
}
