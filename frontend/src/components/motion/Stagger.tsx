"use client";

import { m, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";

type StaggerElement = "div" | "tbody" | "section";
type StaggerItemElement = "div" | "tr";

interface StaggerProps {
  children: ReactNode;
  className?: string;
  /** Render element tag (use "tbody" when staggering table rows). */
  as?: StaggerElement;
  /** Initial delay before first child animates (seconds). */
  delayChildren?: number;
  /** Stagger step between children in seconds (defaults to 0.06 = 60 ms). */
  staggerChildren?: number;
  inView?: boolean;
}

const EASE = [0.22, 1, 0.36, 1] as const;

const itemVariants = {
  hidden: { opacity: 0, y: 12 },
  visible: {
    opacity: 1,
    y: 0,
    transition: { duration: 0.4, ease: EASE },
  },
};

export function Stagger({
  children,
  className,
  as = "div",
  delayChildren = 0,
  staggerChildren = 0.06,
  inView = false,
}: StaggerProps) {
  const prefersReduced = useReducedMotion();

  if (prefersReduced) {
    const StaticTag = as;
    return <StaticTag className={className}>{children}</StaticTag>;
  }

  const variants = {
    hidden: {},
    visible: {
      transition: {
        staggerChildren,
        delayChildren,
      },
    },
  };

  const MotionTag =
    as === "tbody" ? m.tbody : as === "section" ? m.section : m.div;

  if (inView) {
    return (
      <MotionTag
        className={className}
        variants={variants}
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, amount: 0.1 }}
      >
        {children}
      </MotionTag>
    );
  }

  return (
    <MotionTag
      className={className}
      variants={variants}
      initial="hidden"
      animate="visible"
    >
      {children}
    </MotionTag>
  );
}

export function StaggerItem({
  children,
  className,
  as = "div",
}: {
  children: ReactNode;
  className?: string;
  /** Render element tag (use "tr" inside `<Stagger as="tbody">`). */
  as?: StaggerItemElement;
}) {
  const prefersReduced = useReducedMotion();

  if (prefersReduced) {
    const StaticTag = as;
    return <StaticTag className={className}>{children}</StaticTag>;
  }

  const MotionTag = as === "tr" ? m.tr : m.div;

  return (
    <MotionTag className={className} variants={itemVariants}>
      {children}
    </MotionTag>
  );
}
