import Link from "next/link";
import { CtaBand, SectionHead } from "@/components/ui";

function Prose({ num, title, children }: { num: string; title: string; children: React.ReactNode }) {
  return (
    <div data-reveal style={{ maxWidth: 720, marginBottom: 56 }}>
      <div className="card-num card-num-rule" style={{ maxWidth: 80 }}>
        {num}
      </div>
      <h3 style={{ fontSize: 24, marginBottom: 14 }}>{title}</h3>
      <div style={{ color: "var(--muted)", display: "grid", gap: 14 }}>{children}</div>
    </div>
  );
}

export default function About() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
          <span className="eyebrow">About</span>
          <h1 style={{ margin: "28px 0 26px" }}>
            A mirror, <em>not a judge.</em>
          </h1>
          <p className="lede" style={{ margin: "0 auto" }}>
            Unpause was built for the YTL AI Lab Hackathon by a team of one designer and three
            engineers who have all bombed an answer they knew.
          </p>
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Why we built it"
            title={
              <>
                Three things wrong <em>with mock exams.</em>
              </>
            }
          />
          <Prose num="01" title="They score instead of teach">
            <p>
              A mock interview ends with a number. Numbers freeze people. Nobody retries an answer
              they were just graded on, and the grade arrives too late to change anything.
            </p>
          </Prose>
          <Prose num="02" title="They interrupt">
            <p>
              A human mock interviewer talks over the exact moment your answer breaks. The pause,
              the fade, the rush — all invisible, because the other person is already on their next
              question.
            </p>
          </Prose>
          <Prose num="03" title="They average you">
            <p>
              Most tools compare you to a population. Your pauses get scored against a threshold
              built from somebody else's speech, and suddenly your normal way of talking is a
              defect.
            </p>
          </Prose>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="The problem underneath"
            title={
              <>
                The moment breaks <em>mid-answer.</em>
              </>
            }
            lede="High-pressure answers do not fail at the end, where a score lives. They fail mid-answer: a long pause at 0:14, a voice that drops at 0:26. Fix it there and the whole answer survives. That is the only moment Unpause works in."
          />
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Design decisions"
            title={
              <>
                What we removed <em>on purpose.</em>
              </>
            }
          />
          <Prose num="01" title="No score, anywhere">
            <p>
              There is no number attached to you in the product. Not a percentage, not a rating, not
              a trend line. A score would make it a judge, and a judge gets argued with instead of
              used.
            </p>
          </Prose>
          <Prose num="02" title="No accent, pace or filler policing">
            <p>
              Your accent, your pace, your pauses and your fillers are on the amnesty list. They are
              how you speak. Flagging them trains people to sand themselves down, not to answer
              better.
            </p>
          </Prose>
          <Prose num="03" title="No dashboard">
            <p>
              One cause, in one sentence, at the moment it helps. Not eight charts. If the evidence
              is thin, the product says it doesn't know instead of inventing a number.
            </p>
          </Prose>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Disagreement"
            title={
              <>
                Why you can <em>disagree with it.</em>
              </>
            }
            lede="Every diagnosis is a testable claim, not a verdict. It quotes your own words back to you and states its evidence — a pause of 1.8 seconds against your normal 0.5. You can see exactly what it saw and decide it was wrong. Wrong diagnoses are how the baseline learns you, and you are never penalised for rejecting one."
          />
        </div>
      </section>

      <section className="band">
        <div className="container">
          <SectionHead
            eyebrow="Team"
            title={
              <>
                Four people, <em>one hackathon.</em>
              </>
            }
          />
          <div className="card-grid">
            <div className="card" data-reveal style={{ textAlign: "center" }}>
              <div className="proof-num">1</div>
              <p className="proof-label">weekend to build the loop</p>
            </div>
            <div className="card" data-reveal style={{ textAlign: "center", ["--d" as string]: "60ms" }}>
              <div className="proof-num">0</div>
              <p className="proof-label">raw recordings sent to the model</p>
            </div>
            <div className="card" data-reveal style={{ textAlign: "center", ["--d" as string]: "120ms" }}>
              <div className="proof-num">3</div>
              <p className="proof-label">signals per diagnosis, on average</p>
            </div>
          </div>
          <p className="lede" style={{ marginTop: 24 }}>
            Questions or feedback? Write to us at hello@unpause.example — we read everything during
            the hackathon.
          </p>
        </div>
      </section>

      <section className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Keep reading"
            title={
              <>
                Where to <em>go next.</em>
              </>
            }
          />
          <div className="button-row" style={{ marginTop: 0 }}>
            <Link href="/how-it-works" className="btn btn-solid">
              See the loop
            </Link>
            <Link href="/privacy" className="btn btn-ghost">
              What we keep, and what we never see
            </Link>
            <Link href="/pricing" className="btn btn-ghost">
              Why it is free
            </Link>
          </div>
        </div>
      </section>

      <CtaBand
        headline={
          <>
            Practise the moment <em>that breaks you.</em>
          </>
        }
        sub="Free in full. A mirror, not a judge."
      />
    </>
  );
}
