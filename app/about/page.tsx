import { CtaBand, SectionHead } from "@/components/ui";

function Prose({ num, title, children }: { num: string; title: string; children: React.ReactNode }) {
  return (
    <div data-reveal className="about-prose">
      <div className="card-num card-num-rule about-prose-num">{num}</div>
      <h3 style={{ fontSize: 24 }}>{title}</h3>
      <div style={{ color: "var(--muted)", display: "grid", gap: 14 }}>{children}</div>
    </div>
  );
}

export default function About() {
  return (
    <>
      <section className="hero">
        <div className="container-narrow hero-inner">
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
                What we built <em>differently.</em>
              </>
            }
          />
          <Prose num="01" title="No pass-or-fail grade">
            <p>
              Unpause never hands you an exam grade or an employer rating. Helpful delivery stats
              (like speaking pace and eye contact) sit quietly inside your optional Details drawer
              and debrief so you can track your own progress without feeling judged.
            </p>
          </Prose>
          <Prose num="02" title="No accent policing">
            <p>
              Your accent is never scored or penalised. Pacing, pauses, and filler highlights are
              shown privately as gentle reminders for your own awareness — not defects to erase.
            </p>
          </Prose>
          <Prose num="03" title="Calm room first, details on demand">
            <p>
              During a live answer, you see a quiet 1-on-1 room and plain-English coaching — not a
              cluttered wall of gauges. Deeper delivery charts stay tucked away until you open
              Details or review your debrief.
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
            Questions or feedback? Visit our{" "}
            <a
              href="https://github.com/Ee0422/unpause"
              target="_blank"
              rel="noreferrer"
              style={{ textDecoration: "underline", textUnderlineOffset: 3 }}
            >
              GitHub repository
            </a>{" "}
            to open an issue or follow our progress.
          </p>
        </div>
      </section>

      <section id="credits" className="band band-alt">
        <div className="container">
          <SectionHead
            eyebrow="Credits"
            title={
              <>
                Open-source models &amp; <em>acknowledgements.</em>
              </>
            }
            lede="Unpause stands on the shoulders of open research, open-weight models, and developer tools. Full license details live in THIRD_PARTY_NOTICES.md in our repository."
          />
          <div className="card-grid grid-two">
            <div className="card" data-reveal>
              <h3>Speech &amp; Voice</h3>
              <p>
                <strong>faster-whisper</strong> (SYSTRAN, MIT) &amp; <strong>OpenAI Whisper</strong>{" "}
                (MIT) for live English transcription; <strong>Silero VAD</strong> (MIT) &amp;{" "}
                <strong>WebRTC VAD</strong> (BSD-3-Clause) for speech detection;{" "}
                <strong>Kokoro-82M</strong> (hexgrad, Apache-2.0), <strong>kokoro-onnx</strong>{" "}
                (thewh1teagle, MIT), and <strong>eSpeak NG</strong> (GPL-3.0) for interviewer voice
                synthesis.
              </p>
            </div>
            <div className="card" data-reveal style={{ ["--d" as string]: "60ms" }}>
              <h3>Camera, Framing &amp; Coaching</h3>
              <p>
                <strong>Google MediaPipe Face Landmarker</strong> (Apache-2.0) for on-device face,
                gaze, and expression landmarks; <strong>DeepFashion2</strong> (Ge et al., CVPR 2019 —
                non-commercial research dataset) &amp; <strong>YOLOv8n-DeepFashion2</strong> for
                optional pre-session framing/outfit checks; <strong>Google Gemini API</strong> for
                adaptive questions and debriefs.
              </p>
            </div>
            <div className="card" data-reveal style={{ ["--d" as string]: "120ms" }}>
              <h3>Web, Backend &amp; Typography</h3>
              <p>
                Built with <strong>Next.js</strong>, <strong>React</strong>, <strong>FastAPI</strong>,{" "}
                <strong>Uvicorn</strong>, <strong>OpenCV</strong> (Apache-2.0),{" "}
                <strong>ONNX Runtime</strong> (MIT), and <strong>Supabase</strong> for private
                authentication and saved history. Typeset in <strong>Inter</strong> and{" "}
                <strong>Instrument Serif</strong> (SIL OFL 1.1).
              </p>
            </div>
            <div className="card" data-reveal style={{ ["--d" as string]: "180ms" }}>
              <h3>Hackathon &amp; License</h3>
              <p>
                Originally built for the <strong>YTL AI Lab Hackathon</strong>. Released under the{" "}
                <strong>PolyForm Noncommercial 1.0.0</strong> license — free for personal and
                non-commercial interview practice.
              </p>
            </div>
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
