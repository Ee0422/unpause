"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { CountUp } from "@/lib/reveal";
import { Card, CtaBand, FaqItem, SectionHead } from "@/components/ui";

const heroWords = [
  { text: "Turn", serif: false },
  { text: "every", serif: false },
  { text: "pause", serif: false },
  { text: "into", serif: false },
  { text: "progress.", serif: true },
];

const stages = [
  {
    num: "01",
    name: "detect",
    title: "Signals, measured against you.",
    body: "Long pauses, a fading voice, sudden rushing, filler words. All measured against your own baseline, on your device.",
    verdict: "missing fact · 0:14",
    lines: [
      { text: "so we had this big launch and, um, it was a really busy", time: "0:02", flag: false },
      { text: "time for the team, and", time: "0:09", flag: false },
      { text: "so yeah, that's basically what I did there", time: "0:14", flag: true },
    ],
  },
  {
    num: "02",
    name: "analyse",
    title: "A cause, not a dashboard.",
    body: "When a signal matters, it is named in plain words. One cause, not a wall of numbers.",
    verdict: "broken transition · 0:26",
    lines: [
      { text: "the rollout went fine in the first two weeks", time: "0:17", flag: false },
      { text: "and then, and then in march we", time: "0:22", flag: true },
      { text: "we also did hiring, that was separate", time: "0:26", flag: false },
    ],
  },
  {
    num: "03",
    name: "feedback",
    title: "One line, then a retry.",
    body: "A second later, one sentence and one move. Then the same question comes back for a retry, at your own pace.",
    verdict: "nerves · 0:48",
    lines: [
      { text: "I think the main thing was, I think it was mostly", time: "0:31", flag: true },
      { text: "the latency dropped by about forty percent", time: "0:38", flag: false },
      { text: "so yeah, I think that went pretty well overall", time: "0:48", flag: false },
    ],
  },
];

const mockCards = [
  {
    num: "01",
    title: "Your baseline, not an average",
    children:
      "Your normal pause is your normal pause. Signals are measured against how you actually speak, never a population average.",
  },
  {
    num: "02",
    title: "No single signal decides",
    children:
      "A long pause on its own proves nothing. A diagnosis only lands when the evidence stacks up, and it says so when it doesn't.",
  },
  {
    num: "03",
    title: "Gentle coaching, at your pace",
    children:
      "Quick spoken nudges wait for natural pauses by default (and can be muted anytime), while detailed feedback arrives right after you finish answering.",
  },
];

const videoCards = [
  {
    num: "01",
    title: "The camera is optional",
    children:
      "Turn the camera off anytime in Settings, or hide your own video while keeping eye-contact coaching on.",
  },
  {
    num: "02",
    title: "It notices your face, privately",
    children:
      "Your expressions and eye contact are read live in your browser without recording or saving any video.",
  },
  {
    num: "03",
    title: "It is a mirror",
    children:
      "No employer rating — what the camera notices is shown only to you so you can catch habits like looking away or tensing up.",
  },
];

const faqs = [
  {
    q: "Is this another mock-interview tool?",
    a: "No. A mock exam grades you after it is too late. Unpause listens while you answer, explains what to sharpen right after each turn, and lets you retry or take a tailored follow-up.",
  },
  {
    q: "Are my voice or video recorded?",
    a: "No. Your voice and camera feed are processed live only to generate your live notes and coaching feedback. Raw audio and video are never recorded, stored, or used to train AI.",
  },
  {
    q: "Will it judge my accent?",
    a: "Never. Your accent is never scored or judged. Unpause highlights pacing, pauses, and filler words privately for you — never as a pass-or-fail grade.",
  },
  {
    q: "What kind of feedback do I get?",
    a: "Clear, everyday coaching: what landed well, one specific thing to sharpen (quoting your own words), a follow-up question, and a full summary at the end of your session.",
  },
  {
    q: "Why is the camera optional?",
    a: "Because the camera is there to help you, not test you. Use it to check your eye contact and framing, hide your self-view if it distracts you, or switch it off completely.",
  },
  {
    q: "How long do I get for an answer?",
    a: "As long as you need. There is no fixed countdown timer: take your time on each answer and press Done answering whenever you are ready.",
  },
  {
    q: "How much does it cost?",
    a: "Nothing. Unpause is free for personal, non-commercial practice. It was built for the YTL AI Lab Hackathon and stays free to use.",
  },
  {
    q: "Can anyone else see my answers?",
    a: "No. Your practice history and debriefs belong to your account and are visible only to you. You can delete them anytime.",
  },
  {
    q: "Can it be used to screen candidates?",
    a: "It cannot and is not built for it. Unpause is a self-practice tool for candidates, not for screening or evaluating other people.",
  },
];

function KineticHero() {
  const [inClass, setInClass] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setInClass(true), 80);
    return () => clearTimeout(t);
  }, []);
  return (
    <h1 className={`kinetic${inClass ? " in" : ""}`}>
      {heroWords.map((w, i) => (
        <span key={i}>
          <span className="kinetic-word" style={{ ["--wd" as string]: `${i * 55}ms` }}>
            <span style={w.serif ? { fontFamily: "var(--font-serif), Georgia, serif", fontStyle: "italic", fontWeight: 400, color: "var(--clay)" } : undefined}>
              {w.text}
            </span>
          </span>
          {i < heroWords.length - 1 ? " " : ""}
        </span>
      ))}
    </h1>
  );
}

function ScrollSection() {
  const sectionRef = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState(0);
  const [flood, setFlood] = useState(0);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const onScroll = () => {
      const el = sectionRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const vh = window.innerHeight;
      // sticky viewport occupies [rect.top, rect.top + vh]; section height is 3vh extra
      const total = rect.height - vh;
      const passed = Math.min(Math.max(-rect.top, 0), total);
      const idx = total > 0 ? Math.round((passed / total) * 2) : 0;
      setStage((prev) => {
        if (prev !== idx) setFlood((f) => f + 1);
        return idx;
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const s = stages[stage];
  const floodColors = ["clay", "teal", "clay"];

  return (
    <section className="scroll-section" ref={sectionRef} style={{ height: "calc(300svh)" }}>
      <div className="scroll-sticky">
        <div className="container">
          <div className="section-head">
            <h2 className="has-mask">
              <span className="mask-head" data-reveal>
                <span>
                  One spoken answer,{" "}
                  <em>read three ways.</em>
                </span>
              </span>
            </h2>
          </div>
          <div className="scroll-grid">
            <div className="stage-list">
              {stages.map((st, i) => (
                <div key={st.num} className={`stage${i === stage ? " active" : ""}`}>
                  <span className="stage-eyebrow-num">
                    {st.num} · {st.name}
                  </span>
                  <h3>{st.title}</h3>
                  <p>{st.body}</p>
                </div>
              ))}
            </div>
            <div className="live-script" aria-live="polite">
              <div className="live-script-flood" aria-hidden="true">
                {flood > 0 && (
                  <span key={flood} className={`flood-circle ${floodColors[stage]} animate`} />
                )}
              </div>
              {s.lines.map((l, i) => (
                <div key={`${stage}-${i}`} className={`ls-line${l.flag ? " flagged" : ""}`}>
                  <span className="ls-text">{l.text}</span>
                  <span className="ls-time">{l.time}</span>
                </div>
              ))}
              <div className="ls-verdict">
                <span className="ls-verdict-label">What broke</span>
                <span key={s.verdict} className="ls-verdict-tag swap">
                  {s.verdict}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

export default function Home() {
  return (
    <>
      {/* Hero */}
      <section className="hero">
        <div className="container-narrow hero-inner">
          <KineticHero />
          <p className="lede">
            Unpause is a real-time training coach for high-pressure Q&A: job interviews, thesis
            defences, pitch Q&A. While you speak it hears what a transcript loses — long pauses, a
            voice that fades, sudden rushing, filler words, optionally your face — then names why
            you stumbled and how to fix it, on the spot.
          </p>
          <div className="hero-buttons">
            <Link href="/dashboard" className="btn btn-solid">
              Start practising — free
            </Link>
            <Link href="/how-it-works" className="btn btn-ghost">
              See the loop
            </Link>
          </div>
          <p className="small-print hero-fineprint">
            No card. Your voice and video are never recorded or stored.
          </p>
        </div>
      </section>

      {/* Product panel */}
      <section className="band" style={{ borderTop: 0, paddingTop: 0 }}>
        <div className="container">
          <div className="product-panel" data-reveal>
            <div className="product-window">
              <div className="pw-titlebar">
                <span className="pw-dot red" />
                <span className="pw-dot yellow" />
                <span className="pw-dot green" />
                <span style={{ marginLeft: 10 }}>The diagnosis</span>
              </div>
              <div className="pw-body">
                <span className="pw-tag">A story that didn't land</span>
                <p className="serif-quote pw-quote">
                  so we had this big launch and, um, it was a really busy time for the team, and
                </p>
                <p className="pw-line">
                  You described the work. You never said what changed because of it.
                </p>
                <div className="pw-move">
                  <strong style={{ color: "var(--ink)" }}>One move:</strong> end the story with one
                  number or one outcome. What was different after the launch?
                </div>
                <p className="small-print">
                  long pause 1.8s · voice dropped to 71% · your normal pause is 0.5s
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Proof strip */}
      <section className="band band-alt">
        <div className="container">
          <div className="proof-strip">
            <div data-reveal>
              <div className="proof-num">
                <CountUp to={20} suffix="s" />
              </div>
              <p className="proof-label">rewound, then answered again</p>
            </div>
            <div data-reveal style={{ ["--d" as string]: "60ms" }}>
              <div className="proof-num">
                <CountUp to={2} suffix="s" />
              </div>
              <p className="proof-label">until the diagnosis lands</p>
            </div>
            <div data-reveal style={{ ["--d" as string]: "120ms" }}>
              <div className="proof-num">
                <CountUp to={0} />
              </div>
              <p className="proof-label">raw audio or video recordings stored</p>
            </div>
          </div>
        </div>
      </section>

      {/* Scroll stages */}
      <ScrollSection />

      {/* Mock exam band */}
      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Why practice feels different here"
            title={
              <>
                A mock exam is <em>not training.</em>
              </>
            }
            lede="A mock interview scores you after the fact. Unpause works the moment the answer breaks, while you still have the question in front of you."
          />
          <div className="card-grid">
            {mockCards.map((c) => (
              <Card key={c.num} num={c.num} title={c.title}>
                {c.children}
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* Amnesty band */}
      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="The amnesty list"
            title={
              <>
                Judged against you, <em>never an average.</em>
              </>
            }
            lede="These are never scored. They are how you speak, not how well you speak."
          />
          <div className="amnesty-list" data-reveal>
            <span className="amnesty-item">
              <span className="tick">✓</span> Your accent
            </span>
            <span className="amnesty-item">
              <span className="tick">✓</span> Your pace
            </span>
            <span className="amnesty-item">
              <span className="tick">✓</span> Your pauses
            </span>
            <span className="amnesty-item">
              <span className="tick">✓</span> Your fillers
            </span>
          </div>
          <p className="lede" style={{ marginTop: 24 }}>
            Your accent is never judged. Pace, pauses, and filler words are highlighted privately
            so you can spot habits — never as a pass-or-fail grade.
          </p>
        </div>
      </section>

      {/* Audio/face band */}
      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Optional video"
            title={
              <>
                Audio only. <em>Or audio and face.</em>
              </>
            }
            lede="The camera is a mirror. It helps you keep steady eye contact and notice facial tension while you answer — with zero video recorded or saved."
          />
          <div className="card-grid">
            {videoCards.map((c) => (
              <Card key={c.num} num={c.num} title={c.title}>
                {c.children}
              </Card>
            ))}
          </div>
          <div className="button-row">
            <Link href="/dashboard" className="btn btn-solid">
              Start practising — free
            </Link>
            <Link href="/how-it-works" className="btn btn-ghost">
              How the video module works
            </Link>
          </div>
        </div>
      </section>

      {/* FAQ */}
      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="FAQ"
            title={
              <>
                Questions people <em>actually ask</em>
              </>
            }
          />
          <div className="faq-grid">
            {faqs.map((f, i) => (
              <FaqItem key={f.q} q={f.q} a={f.a} />
            ))}
          </div>
        </div>
      </section>

      <CtaBand
        headline={
          <>
            Your next interview is not going to <em>rehearse you.</em>
          </>
        }
        sub="One diagnosis, one retry, your own pace. Free in full."
      />
    </>
  );
}
