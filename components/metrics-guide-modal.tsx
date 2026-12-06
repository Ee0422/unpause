"use client";

import { useEffect } from "react";
import { createPortal } from "react-dom";
import { METRICS_GUIDE } from "@/lib/metrics-guide";

interface MetricsGuideModalProps {
  open: boolean;
  highlightId?: string | null;
  onClose: () => void;
}

export default function MetricsGuideModal({
  open,
  highlightId = null,
  onClose,
}: MetricsGuideModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open || typeof document === "undefined") return null;

  const speaking = METRICS_GUIDE.filter((m) => m.group === "speaking");
  const camera = METRICS_GUIDE.filter((m) => m.group === "camera");

  const renderCard = (item: (typeof METRICS_GUIDE)[number]) => (
    <article
      key={item.id}
      className={`mg-card${highlightId === item.id ? " active" : ""}`}
    >
      <strong className="mg-card-name">{item.name}</strong>
      <p className="mg-desc">{item.whatItIs}</p>
      <details className="mg-more">
        <summary className="mg-more-sum">
          <span>Standard &amp; how to improve</span>
          <span className="fx-chevron" aria-hidden="true" />
        </summary>
        <div className="mg-more-body">
          <p className="mg-std">
            <span>Standard:</span> {item.target}
          </p>
          <p className="mg-tip">
            <span>How to improve:</span> {item.howToImprove}
          </p>
        </div>
      </details>
    </article>
  );

  return createPortal(
    <div className="mg-backdrop" onClick={onClose}>
      <div
        className="mg-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Metrics guide"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mg-head">
          <div>
            <span className="eyebrow">Metrics guide</span>
            <h2 className="mg-title">What each metric means</h2>
          </div>
          <button
            type="button"
            className="dd-close"
            onClick={onClose}
            aria-label="Close metrics guide"
          >
            ✕
          </button>
        </div>

        <div className="mg-body">
          <div className="mg-group">
            <h3 className="mg-group-title">Speaking delivery</h3>
            <div className="mg-grid">{speaking.map(renderCard)}</div>
          </div>

          <div className="mg-group">
            <h3 className="mg-group-title">Camera presence</h3>
            <div className="mg-grid">{camera.map(renderCard)}</div>
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}
