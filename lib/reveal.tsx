"use client";

import { useEffect, useRef, useState } from "react";

const reduced = () =>
  typeof window !== "undefined" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export function RevealInit() {
  useEffect(() => {
    if (reduced()) {
      document.querySelectorAll("[data-reveal]").forEach((el) => el.classList.add("in"));
      return;
    }
    const isTitle = (el: Element) =>
      (el.tagName === "H1" || el.tagName === "H2" || el.tagName === "H3") &&
      !el.classList.contains("kinetic") &&
      !el.classList.contains("has-mask") &&
      !el.classList.contains("title-in");

    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          if (e.target.hasAttribute("data-reveal")) e.target.classList.add("in");
          else e.target.classList.add("title-in");
          io.unobserve(e.target);
        });
      },
      { threshold: 0.1, rootMargin: "0px 0px -40px 0px" }
    );

    const register = (root: ParentNode) => {
      root.querySelectorAll("h1, h2, h3, .section-label").forEach((el) => {
        if (el.classList.contains("section-label")) io.observe(el);
        else if (isTitle(el)) io.observe(el);
      });
    };

    document.querySelectorAll("[data-reveal]").forEach((el) => io.observe(el));
    register(document);

    const mo = new MutationObserver((records) => {
      records.forEach((record) => {
        record.addedNodes.forEach((node) => {
          if (!(node instanceof HTMLElement)) return;
          if (isTitle(node) || node.classList.contains("section-label")) io.observe(node);
          register(node);
        });
      });
    });
    mo.observe(document.body, { childList: true, subtree: true });

    return () => {
      io.disconnect();
      mo.disconnect();
    };
  }, []);
  return null;
}

/** Count-up number that runs when it scrolls into view. */
export function CountUp({
  to,
  suffix = "",
  duration = 900,
}: {
  to: number;
  suffix?: string;
  duration?: number;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const [val, setVal] = useState(to);
  const started = useRef(false);
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    if (reduced()) return;
    setVal(0);
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      (entries) => {
        if (entries[0].isIntersecting && !started.current) {
          started.current = true;
          const start = performance.now();
          const tick = (now: number) => {
            const p = Math.min(1, (now - start) / duration);
            const v = Math.round(to * (1 - Math.pow(1 - p, 3)));
            if (mounted.current) setVal(v);
            if (p < 1) requestAnimationFrame(tick);
            else el.dispatchEvent(new CustomEvent("countlanded", { bubbles: true }));
          };
          requestAnimationFrame(tick);
          io.disconnect();
        }
      },
      { threshold: 0.4 }
    );
    io.observe(el);
    return () => {
      mounted.current = false;
      io.disconnect();
    };
  }, [to, duration]);

  return (
    <span ref={ref}>
      {val}
      {suffix}
    </span>
  );
}

/** Header hide-on-scroll-down, return-on-scroll-up + reading progress bar. */
export function useScrollChrome(progressRef: React.RefObject<HTMLDivElement | null>) {
  const [hidden, setHidden] = useState(false);

  useEffect(() => {
    let lastY = window.scrollY;
    let ticking = false;

    const onScroll = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        const y = window.scrollY;
        const doc = document.documentElement;
        const max = doc.scrollHeight - window.innerHeight;
        if (progressRef.current) {
          progressRef.current.style.width = max > 0 ? `${(y / max) * 100}%` : "0%";
        }
        if (y > 140 && y > lastY + 4) setHidden(true);
        else if (y < lastY - 4 || y <= 140) setHidden(false);
        lastY = y;
        ticking = false;
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [progressRef]);

  return hidden;
}

/** Mobile bottom CTA appears after 300px scroll. */
export function useMobileCta() {
  const [show, setShow] = useState(false);
  useEffect(() => {
    let lastY = window.scrollY;
    let ticking = false;

    const onScroll = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        const y = window.scrollY;
        if (y <= 300) setShow(false);
        else if (y > lastY + 4) setShow(false);
        else if (y < lastY - 4) setShow(true);
        lastY = y;
        ticking = false;
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener("scroll", onScroll);
  }, []);
  return show;
}

/** Ripple + 14-particle burst on any .btn press. Delegated globally. */
export function ButtonEffects() {
  useEffect(() => {
    if (reduced()) return;

    const onPointerDown = (e: PointerEvent) => {
      const btn = (e.target as HTMLElement).closest(".btn");
      if (!btn) return;

      const rect = btn.getBoundingClientRect();
      const size = Math.max(rect.width, rect.height);
      const rip = document.createElement("span");
      rip.className = "ripple";
      rip.style.width = rip.style.height = `${size}px`;
      rip.style.left = `${e.clientX - rect.left - size / 2}px`;
      rip.style.top = `${e.clientY - rect.top - size / 2}px`;
      btn.appendChild(rip);
      setTimeout(() => rip.remove(), 540);

      const colors = ["#B4552B", "#2F6F6B", "#14161A"];
      for (let i = 0; i < 14; i++) {
        const p = document.createElement("span");
        p.className = "burst-particle animate";
        const angle = (Math.PI * 2 * i) / 14 + Math.random() * 0.5;
        const dist = 46 + Math.random() * 40;
        p.style.left = `${e.clientX}px`;
        p.style.top = `${e.clientY}px`;
        p.style.background = colors[i % 3];
        p.style.setProperty("--bx", `${Math.cos(angle) * dist}px`);
        p.style.setProperty("--by", `${Math.sin(angle) * dist}px`);
        document.body.appendChild(p);
        setTimeout(() => p.remove(), 560);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, []);
  return null;
}

/** Pointer-following light sweep for .sweep-host elements. Delegated globally. */
export function SweepEffects() {
  useEffect(() => {
    if (reduced()) return;
    const onMove = (e: PointerEvent) => {
      const host = (e.target as HTMLElement).closest(".sweep-host");
      if (!host) return;
      const rect = host.getBoundingClientRect();
      const sweep = host.querySelector<HTMLElement>(".sweep");
      if (sweep) {
        sweep.style.setProperty("--mx", `${e.clientX - rect.left}px`);
        sweep.style.setProperty("--my", `${e.clientY - rect.top}px`);
      }
    };
    document.addEventListener("pointermove", onMove);
    return () => document.removeEventListener("pointermove", onMove);
  }, []);
  return null;
}
