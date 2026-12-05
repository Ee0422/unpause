import Link from "next/link";
import { CtaBand, FaqItem, SectionHead } from "@/components/ui";

const includes = [
  "Three questions per session, each with a diagnosis and a retry",
  "A warm-up before every session to set your baseline",
  "Audio detection for pauses, fading volume, rushing and filler words",
  "Optional video module: your face as a mirror, on your device",
  "A private record of every answer and its timing, visible only to you",
  "A session summary you can review after every run",
  "Retry any answer, at your own pace, as many times as you want",
  "Free in full for non-commercial use, forever during the hackathon",
];

const accessFaqs = [
  {
    q: "Is there really no paid tier?",
    a: "Really. Unpause was built for the YTL AI Lab Hackathon and is free in full. There is no paid tier, no trial, no card, and no plan to sell anything.",
  },
  {
    q: "Can I use it commercially?",
    a: "Non-commercial use is what it is built for: candidates practising for their own interviews. If you want to embed it in a commercial product, talk to us.",
  },
  {
    q: "Why is a coach like this free?",
    a: "Because the point of the hackathon build is to prove the loop works: detect, analyse, feedback, retry. Charging for it would change who it serves.",
  },
  {
    q: "What happens after the hackathon?",
    a: "The code and the design stay open. If it grows, it stays a self-practice tool for candidates, never a screening tool for anyone else.",
  },
  {
    q: "Do I need an account?",
    a: "The practice room sits behind a login so your answers stay private to you. Signing up needs a name, an email and eight characters or more.",
  },
];

export default function Pricing() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
          <span className="eyebrow">Pricing</span>
          <h1 style={{ margin: "28px 0 26px" }}>
            Nothing to buy. <em>Plenty to practise.</em>
          </h1>
          <p className="lede" style={{ margin: "0 auto" }}>
            Unpause is free in full. There is one plan and it is the one you are already on.
          </p>
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="What free includes"
            title={
              <>
                Everything, <em>actually everything.</em>
              </>
            }
          />
          <div className="card" data-reveal style={{ maxWidth: 820 }}>
            {includes.map((item) => (
              <p
                key={item}
                style={{
                  display: "flex",
                  gap: 12,
                  alignItems: "flex-start",
                  marginBottom: 16,
                  color: "var(--ink)",
                  fontSize: 16,
                }}
              >
                <span className="tick" style={{ marginTop: 4 }}>✓</span>
                {item}
              </p>
            ))}
          </div>
          <p className="lede" style={{ marginTop: 24 }}>
            There is nothing to buy. No card, no trial, no upgrade path on the screen, no lock on
            any feature above.
          </p>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Why it is free"
            title={
              <>
                Built for a hackathon, <em>given away.</em>
              </>
            }
            lede="Unpause exists to prove one loop: detect, analyse, feedback, retry. The YTL AI Lab Hackathon paid for that proof. A candidate under pressure shouldn't pay to practise."
          />
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="What free does not buy"
            title={
              <>
                Free has limits. <em>The right ones.</em>
              </>
            }
            lede="Three things Unpause will never produce, at any price."
          />
          <div className="card-grid">
            <div className="card" data-reveal>
              <h3>No score</h3>
              <p>
                There is no number attached to you anywhere in the product. A score would make it a
                judge, and Unpause is a mirror.
              </p>
            </div>
            <div className="card" data-reveal style={{ ["--d" as string]: "60ms" }}>
              <h3>No certificate</h3>
              <p>
                Practice is not a credential. Nobody finishes Unpause with a badge to show an
                employer, and that is deliberate.
              </p>
            </div>
            <div className="card" data-reveal style={{ ["--d" as string]: "120ms" }}>
              <h3>No report about anyone else</h3>
              <p>
                It cannot produce a report on a candidate for an interviewer. It is a self-practice
                tool, not a screening tool.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Access"
            title={
              <>
                Questions about <em>access</em>
              </>
            }
          />
          <div className="faq-grid">
            {accessFaqs.map((f) => (
              <FaqItem key={f.q} q={f.q} a={f.a} />
            ))}
          </div>
          <div className="button-row">
            <Link href="/dashboard" className="btn btn-solid">
              Start practising — free
            </Link>
          </div>
        </div>
      </section>

      <CtaBand
        headline={
          <>
            The plan is free. <em>The practice is yours.</em>
          </>
        }
        sub="One diagnosis, one retry, your own pace. Nothing to buy."
      />
    </>
  );
}
