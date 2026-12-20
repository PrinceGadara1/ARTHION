"use client";

import { m, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";

interface RevealProps {
  children: ReactNode;
  className?: string;
  /** Delay in seconds before animating in. */
  delay?: number;
  /** Trigger when scrolled into view instead of immediately on mount. */
  inView?: boolean;
}

const EASE = [0.22, 1, 0.36, 1] as const;

export function Reveal({
  children,
  className,
  delay = 0,
  inView = false,
}: RevealProps) {
  const prefersReduced = useReducedMotion();

  if (prefersReduced) {
    return <div className={className}>{children}</div>;
  }

  const target = { opacity: 1, y: 0 };
  const transition = { duration: 0.45, delay, ease: EASE };

  if (inView) {
    return (
      <m.div
        className={className}
        initial={{ opacity: 0, y: 12 }}
        whileInView={target}
        viewport={{ once: true, amount: 0.15 }}
        transition={transition}
      >
        {children}
      </m.div>
    );
  }

  return (
    <m.div
      className={className}
      initial={{ opacity: 0, y: 12 }}
      animate={target}
      transition={transition}
    >
      {children}
    </m.div>
  );
}
