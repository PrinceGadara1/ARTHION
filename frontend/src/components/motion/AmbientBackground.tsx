"use client";

import { useEffect, useRef } from "react";

/**
 * Fixed decorative canvas behind the entire app:
 * - 3 slowly drifting radial aurora gradients (transform-only CSS keyframes)
 * - Market mood tint driven by `--mood` on `<html>` (0 neutral, 1 up, -1 down)
 * - Subtle inline-SVG film-grain overlay
 * - Pointer-tracked spotlight (rAF-throttled, disabled on touch & reduced motion)
 */
export function AmbientBackground() {
  const spotlightRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = spotlightRef.current;
    if (!el || typeof window === "undefined") {
      return;
    }

    const canHover = window.matchMedia("(hover: hover) and (pointer: fine)");
    const prefersReduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    );

    if (!canHover.matches || prefersReduced.matches) {
      return;
    }

    let rafId = 0;
    let nextX = 0;
    let nextY = 0;

    const flush = () => {
      rafId = 0;
      el.style.setProperty("--mx", `${nextX}px`);
      el.style.setProperty("--my", `${nextY}px`);
      if (el.dataset.active !== "true") {
        el.dataset.active = "true";
      }
    };

    const onPointerMove = (event: PointerEvent) => {
      if (event.pointerType === "touch") {
        return;
      }
      nextX = event.clientX;
      nextY = event.clientY;
      if (rafId === 0) {
        rafId = window.requestAnimationFrame(flush);
      }
    };

    const onPointerLeave = () => {
      el.dataset.active = "false";
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onPointerLeave);

    return () => {
      window.removeEventListener("pointermove", onPointerMove);
      document.documentElement.removeEventListener(
        "pointerleave",
        onPointerLeave
      );
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, []);

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden"
    >
      {/* Neutral Ink & Saffron aurora */}
      <div
        className="aurora-blob-a absolute -left-[15%] -top-[20%] h-[58vh] w-[58vw] rounded-full blur-3xl will-change-transform"
        style={{
          background:
            "radial-gradient(circle, rgb(var(--accent) / var(--aurora-opacity)) 0%, transparent 70%)",
        }}
      />
      <div
        className="aurora-blob-b absolute -right-[15%] top-[10%] h-[62vh] w-[55vw] rounded-full blur-3xl will-change-transform"
        style={{
          background:
            "radial-gradient(circle, rgb(var(--glow) / var(--aurora-opacity)) 0%, transparent 70%)",
        }}
      />
      <div
        className="aurora-blob-c absolute -bottom-[25%] left-[20%] h-[55vh] w-[60vw] rounded-full blur-3xl will-change-transform"
        style={{
          background:
            "radial-gradient(circle, rgb(var(--accent) / calc(var(--aurora-opacity) * 0.55)) 0%, transparent 72%)",
        }}
      />

      {/* Mood tint layers: mint for up (--mood > 0), coral for down (--mood < 0) */}
      <div
        className="aurora-mood-up absolute inset-0"
        style={{
          background:
            "radial-gradient(65% 55% at 50% 0%, rgb(var(--positive) / calc(var(--aurora-opacity) * 0.9)), transparent 75%)",
        }}
      />
      <div
        className="aurora-mood-down absolute inset-0"
        style={{
          background:
            "radial-gradient(65% 55% at 50% 0%, rgb(var(--negative) / calc(var(--aurora-opacity) * 0.9)), transparent 75%)",
        }}
      />

      {/* Pointer spotlight */}
      <div
        ref={spotlightRef}
        className="ambient-spotlight absolute inset-0"
        data-active="false"
      />

      {/* Film grain overlay */}
      <div className="film-grain absolute inset-0" />
    </div>
  );
}
