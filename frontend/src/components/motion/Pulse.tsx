"use client";

import { m, useReducedMotion } from "motion/react";

interface PulseProps {
  className?: string;
  /** Dot color classes (defaults to live mint `bg-positive`). */
  colorClassName?: string;
}

/**
 * Small expanding ring indicator for LIVE status dots.
 * Renders a static dot when `prefers-reduced-motion` is active.
 */
export function Pulse({
  className = "",
  colorClassName = "bg-positive",
}: PulseProps) {
  const prefersReduced = useReducedMotion();

  return (
    <span
      aria-hidden="true"
      className={`relative inline-flex h-2 w-2 shrink-0 items-center justify-center ${className}`.trim()}
    >
      {!prefersReduced && (
        <m.span
          className={`absolute inline-flex h-full w-full rounded-full ${colorClassName}`}
          initial={{ scale: 1, opacity: 0.75 }}
          animate={{ scale: 2.35, opacity: 0 }}
          transition={{
            duration: 1.6,
            repeat: Infinity,
            ease: "easeOut",
          }}
        />
      )}
      <span
        className={`relative inline-flex h-2 w-2 rounded-full ${colorClassName}`}
      />
    </span>
  );
}
