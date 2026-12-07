import Link from "next/link";
import { CtaBand, FaqItem, SectionHead } from "@/components/ui";

const points = [
  {
    num: "01",
    title: "No recordings saved",
    children:
      "Your microphone audio and camera video are processed live for real-time feedback and never saved as audio or video files.",
  },
  {
    num: "02",
    title: "Your face stays on your device",
    children:
      "Live expression and eye-contact checks run right inside your browser. If you click Check framing before starting, a single snapshot is checked in memory and discarded right away.",
  },
  {
    num: "03",
    title: "Only text and summary stats reach the AI coach",
    children:
      "When generating tailored questions, feedback, or your debrief, the AI only receives your text transcript and simple delivery numbers (like speaking pace or pause length) — never your raw voice or video.",
  },
  {
    num: "04",
    title: "Your account stays minimal",
    children:
      "Whether you sign in with Google or email, we only keep your basic account details (name, email, and optional profile photo) to keep your practice room private.",
  },
  {
    num: "05",
    title: "Secure sign-in sessions",
    children:
      "Your login is kept active using standard secure session cookies — no ad trackers, analytics pixels, or third-party marketing cookies.",
  },
  {
    num: "06",
    title: "Your debriefs stay private",
    children:
      "Saved transcripts and debriefs are locked to your account so only you can open or view them.",
  },
  {
    num: "07",
    title: "Delete anytime",
    children:
      "You can delete individual sessions or clear all your saved debriefs from Past debriefs whenever you choose.",
  },
];

const privacyFaqs = [
  {
    q: "Do you train a model on my answers?",
    a: "No. Your practice answers are never used to train Unpause models. Only your text transcript and brief delivery stats are sent to generate your personal feedback and debrief.",
  },
  {
    q: "Is my voice or video ever stored?",
    a: "No. Live speech is transcribed in memory and discarded, and live face tracking runs in your browser. Only the text transcript and debrief summary you choose to keep are saved to your account.",
  },
  {
    q: "How long are my session records kept?",
    a: "Only until you delete them. You can remove any session or clear all of your saved debriefs from Past debriefs at any time.",
  },
];

export default function Privacy() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
          <h1 style={{ margin: "28px 0 26px" }}>
            What we keep, and <em>what we never store.</em>
          </h1>
          <p className="lede" style={{ margin: "0 auto" }}>
            Short version: your voice and video are never recorded or stored. Only your text
            notes and debriefs are saved privately to your account.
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
            Practise without <em>leaving recordings behind.</em>
          </>
        }
        sub="No audio or video stored. Your debriefs stay private to you."
      />
    </>
  );
}
