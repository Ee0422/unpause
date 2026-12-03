import Link from "next/link";
import { CtaBand, FaqItem, SectionHead } from "@/components/ui";

const points = [
  {
    num: "01",
    title: "Detection is local",
    children:
      "Every signal — pauses, volume, pace, fillers, optionally facial expression — is measured on your device. Raw audio never leaves it, and no raw recording is ever stored.",
  },
  {
    num: "02",
    title: "The model sees a snippet and numbers",
    children:
      "When a signal matters, the model receives a short text snippet from around that moment and a few numbers, such as a pause of 1.8 seconds against your normal 0.5. It never receives your audio or your face.",
  },
  {
    num: "03",
    title: "The camera is a mirror",
    children:
      "The video module shows your face back to you and nothing else. Expression signals are computed on-device and shown only to you. No frame is stored, sent or scored.",
  },
  {
    num: "04",
    title: "Your account stores three things",
    children:
      "Your name, your email, and a salted hash of your password. Nothing else. No payment details, because there is nothing to pay for.",
  },
  {
    num: "05",
    title: "One cookie, HttpOnly",
    children:
      "Your session is one HttpOnly cookie. It cannot be read by scripts, and it is the only cookie Unpause sets.",
  },
  {
    num: "06",
    title: "Your sessions stay yours",
    children:
      "Session records — your answers, their timing and their diagnoses — are saved so you can review them. They are visible only to you and never shared or exported to anyone else.",
  },
  {
    num: "07",
    title: "Only you can see your answers",
    children:
      "Answers, transcripts and diagnoses are visible only to you. There is no sharing feature, no coach view, no report anyone else can pull.",
  },
];

const privacyFaqs = [
  {
    q: "Do you train a model on my answers?",
    a: "No. Nothing you say or type is used to train anything. The model receives a short snippet and a few numbers to produce one diagnosis, and that is the end of its use.",
  },
  {
    q: "What exactly is 'a short snippet'?",
    a: "Roughly the words around the flagged moment — a sentence or two — plus numbers like pause length and relative volume. Not your whole answer, not your audio.",
  },
  {
    q: "How long are my session records kept?",
    a: "For as long as your account exists. Your answers, their timing and their diagnoses are saved so you can review your progress, and they are visible only to you.",
  },
];

export default function Privacy() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
          <span className="eyebrow">Privacy</span>
          <h1 style={{ margin: "28px 0 26px" }}>
            What we keep, and <em>what we never see.</em>
          </h1>
          <p className="lede" style={{ margin: "0 auto" }}>
            Short version: your voice and your face stay on your device. The model reads a snippet
            and some numbers. Your session records stay yours, and only yours.
          </p>
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="The details"
            title={
              <>
                Seven points, <em>no fine print.</em>
              </>
            }
          />
          <div className="card-grid">
            {points.map((p) => (
              <div className="card sweep-host" key={p.num} data-reveal>
                <div className="sweep" aria-hidden="true" />
                <div className="card-num card-num-rule">{p.num}</div>
                <h3>{p.title}</h3>
                <p>{p.children}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Privacy FAQ"
            title={
              <>
                Questions about <em>your data</em>
              </>
            }
          />
          <div className="faq-grid">
            {privacyFaqs.map((f) => (
              <FaqItem key={f.q} q={f.q} a={f.a} />
            ))}
          </div>
        </div>
      </section>

      <CtaBand
        headline={
          <>
            Practise without <em>leaving anything behind.</em>
          </>
        }
        sub="Detection on your device. Your session records stay yours."
      />
    </>
  );
}
