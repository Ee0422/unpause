import { CtaBand, FaqItem, SectionHead } from "@/components/ui";

const includes = [
  "1-on-1 adaptive interviews tailored to your role, resume, or key terms",
  "Free practice mode with progressive follow-ups from your own words",
  "Natural interviewer voice options plus live notes as you speak",
  "Optional camera mirror with eye-contact, tension, and framing checks",
  "Instant per-answer feedback and unlimited retries at your own pace",
  "A full post-session debrief with stronger answer rewrites",
  "Private saved history with Google or email sign-in — visible only to you",
  "Free for personal, non-commercial use (PolyForm Noncommercial 1.0.0)",
];

const accessFaqs = [
  {
    q: "Is there really no paid tier?",
    a: "Really. Unpause was built for the YTL AI Lab Hackathon and is free for personal, non-commercial practice. There is no paid tier, no trial, and no card required.",
  },
  {
    q: "Can I use it commercially?",
    a: "Non-commercial practice is what it is built for: candidates preparing for their own interviews. Commercial use is not covered under the PolyForm Noncommercial license.",
  },
  {
    q: "Why is a coach like this free?",
    a: "Because candidates preparing under pressure should not have to pay just to practise speaking clearly and getting honest feedback.",
  },
  {
    q: "What happens after the hackathon?",
    a: "The code and design remain open for non-commercial use. Unpause stays a self-practice tool for candidates — never a screening tool for employers.",
  },
  {
    q: "Do I need an account?",
    a: "Signing in (with Google or email and password) keeps your practice history and debriefs private to you so you can review them later.",
  },
];

export default function Pricing() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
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
          <div className="card card-narrow" data-reveal>
            {includes.map((item) => (
              <p key={item} className="card-line card-line-lg">
                <span className="tick">✓</span>
                <span>{item}</span>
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
              <h3>No pass-or-fail rating</h3>
              <p>
                Helpful delivery stats are only there for your own reflection — never as an exam
                grade or something used to rank you.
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
