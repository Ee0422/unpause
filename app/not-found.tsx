import Link from "next/link";

export default function NotFound() {
  return (
    <div className="nf-wrap">
      <span className="nf-code">404</span>
      <h1 style={{ fontSize: "clamp(30px, 4vw, 48px)", marginTop: 12 }}>
        This pause isn't <em>a pause.</em>
      </h1>
      <p className="lede" style={{ margin: "18px auto 36px", textAlign: "center" }}>
        The page you asked for isn't here. Your practice, however, is.
      </p>
      <div className="button-row" style={{ justifyContent: "center", marginTop: 0 }}>
        <Link href="/" className="btn btn-solid">
          Back to the start
        </Link>
        <Link href="/practice" className="btn btn-ghost">
          Enter the practice room
        </Link>
      </div>
    </div>
  );
}
