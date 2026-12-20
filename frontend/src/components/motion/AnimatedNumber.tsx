"use client";

import { useMotionValueEvent, useReducedMotion, useSpring } from "motion/react";
import { useEffect, useRef } from "react";

import {
  formatForRoll,
  type NumberFormatSpec,
} from "@/components/motion/format-number";

interface AnimatedNumberProps {
  value: number;
  format?: NumberFormatSpec;
  locale?: string;
  className?: string;
}

/**
 * Rolls smoothly to a new numeric value using a spring and writes directly
 * to `textContent` to avoid per-frame React re-renders.
 * Renders statically when `prefers-reduced-motion` is enabled.
 */
export function AnimatedNumber({
  value,
  format,
  locale = "en-IN",
  className = "",
}: AnimatedNumberProps) {
  const prefersReduced = useReducedMotion();
  const spanRef = useRef<HTMLSpanElement>(null);
  const safeValue = Number.isFinite(value) ? value : 0;
  const spring = useSpring(safeValue, {
    stiffness: 120,
    damping: 22,
    mass: 0.8,
  });

  useEffect(() => {
    if (prefersReduced || !Number.isFinite(value)) {
      if (spanRef.current) {
        spanRef.current.textContent = formatForRoll(value, format, locale);
      }
      return;
    }
    spring.set(value);
  }, [value, format, locale, prefersReduced, spring]);

  useMotionValueEvent(spring, "change", (latest) => {
    if (prefersReduced || !spanRef.current || !Number.isFinite(value)) {
      return;
    }
    spanRef.current.textContent = formatForRoll(latest, format, locale);
  });

  return (
    <span
      ref={spanRef}
      className={`font-mono tabular-nums ${className}`.trim()}
    >
      {formatForRoll(value, format, locale)}
    </span>
  );
}
