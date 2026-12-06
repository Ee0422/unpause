import Link from "next/link";
import type { ReactNode } from "react";

export function SectionHead({
  eyebrow,
  title,
  lede,
  center = false,
}: {
  eyebrow?: string;
  title: ReactNode;
  lede?: ReactNode;
  center?: boolean;
}) {
  return (
    <div
      className="section-head"
      style={center ? { marginLeft: "auto", marginRight: "auto", textAlign: "center" } : undefined}
    >
      {eyebrow && <p className="section-label">{eyebrow}</p>}
      <h2 className="has-mask">
        <span className="mask-head" data-reveal>
          <span>{title}</span>
        </span>
      </h2>
      {lede && <p className="lede">{lede}</p>}
    </div>
  );
}

export function CtaBand({
  headline,
  sub,
  buttonLabel = "Start practising — free",
  href = "/signup",
}: {
  headline: ReactNode;
  sub?: string;
  buttonLabel?: string;
  href?: string;
}) {
  return (
    <section className="band">
      <div className="container">
        <div className="cta-panel" data-reveal>
          <h2 className="has-mask">
            <span className="mask-head" data-reveal>
              <span>{headline}</span>
            </span>
          </h2>
          {sub && <p className="lede">{sub}</p>}
          <div className="button-row" style={{ justifyContent: "center" }}>
            <Link href={href} className="btn btn-light">
              {buttonLabel}
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}

export function Card({
  num,
  title,
  children,
  className = "",
}: {
  num?: string;
  title: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={`card sweep-host ${className}`} data-reveal>
      <div className="sweep" aria-hidden="true" />
      {num && <div className={`card-num ${num ? "card-num-rule" : ""}`}>{num}</div>}
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}

export function FaqItem({ q, a }: { q: string; a: string }) {
  return (
    <details className="faq-item" data-reveal>
      <summary>
        <span>{q}</span>
        <span className="faq-chev" aria-hidden="true" />
      </summary>
      <div className="faq-body">{a}</div>
    </details>
  );
}
