import Link from "next/link";
import { Suspense } from "react";

export async function Greeting({ searchParams }: { searchParams: Promise<{ name?: string }> }) {
  const { name } = await searchParams;
  const first = (name || "there").slice(0, 40);
  return (
    <div className="thanks-wrap">
      <div className="container-narrow" style={{ textAlign: "center" }}>
        <span className="check-circle" data-reveal aria-hidden="true">
          <svg width="30" height="30" viewBox="0 0 24 24" fill="none">
            <path
              d="M5 12.5L10 17.5L19 7"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
        <h1 style={{ fontSize: "clamp(38px, 5vw, 64px)" }}>
          You're in, <em>{first}.</em>
        </h1>
        <p className="lede" style={{ margin: "20px auto 36px" }}>
          The practice room starts with a warm-up: a few easy seconds of speaking. It sets your
          baseline, and then the real questions begin, at your own pace.
        </p>
        <div className="button-row" style={{ justifyContent: "center" }}>
          <Link href="/practice" className="btn btn-solid">
            Enter the practice room
          </Link>
          <Link href="/how-it-works" className="btn btn-ghost">
            How the loop works
          </Link>
        </div>
        <p className="small-print" style={{ marginTop: 24 }}>
          Detection runs on your device; raw audio never leaves it.
        </p>
      </div>
    </div>
  );
}

export default function Thanks({
  searchParams,
}: {
  searchParams: Promise<{ name?: string }>;
}) {
  return (
    <Suspense fallback={<div className="thanks-wrap" />}>
      <Greeting searchParams={searchParams} />
    </Suspense>
  );
}
