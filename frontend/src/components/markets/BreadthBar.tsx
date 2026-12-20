"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { m, useReducedMotion } from "motion/react";

import { AnimatedNumber } from "@/components/motion/AnimatedNumber";
import { GlassCard } from "@/components/motion/GlassCard";
import type { components } from "@/types/api";

type MarketBreadth = components["schemas"]["MarketBreadth"];

interface BreadthBarProps {
  breadth: MarketBreadth;
}

const INTEGER_FORMAT: Intl.NumberFormatOptions = { maximumFractionDigits: 0 };
const BAR_EASE = [0.22, 1, 0.36, 1] as const;

export function BreadthBar({ breadth }: BreadthBarProps) {
  const prefersReduced = useReducedMotion();
  const { advancers, decliners, unchanged } = breadth;
  const total = advancers + decliners + unchanged;
  const advPct = total > 0 ? (advancers / total) * 100 : 0;
  const unchPct = total > 0 ? (unchanged / total) * 100 : 0;
  const decPct = total > 0 ? (decliners / total) * 100 : 0;

  return (
    <section aria-labelledby="breadth-heading">
      <GlassCard className="p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2
            id="breadth-heading"
            className="text-sm font-semibold tracking-tight text-foreground"
          >
            Market Breadth
          </h2>
          <p className="text-xs text-muted">
            <AnimatedNumber
              value={total}
              format={INTEGER_FORMAT}
              className="text-foreground"
            />{" "}
            {total === 1 ? "stock" : "stocks"} tracked
          </p>
        </div>

        <div
          role="img"
          aria-label={`Advancers ${advancers}, unchanged ${unchanged}, decliners ${decliners} out of ${total} stocks`}
          className="mt-4 flex h-3 w-full overflow-hidden rounded-full bg-border/70"
        >
          {advancers > 0 &&
            (prefersReduced ? (
              <div
                className="h-full bg-positive"
                style={{ width: `${advPct}%` }}
              />
            ) : (
              <m.div
                className="h-full origin-left bg-positive"
                style={{ width: `${advPct}%` }}
                initial={{ scaleX: 0 }}
                whileInView={{ scaleX: 1 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.65, ease: BAR_EASE }}
              />
            ))}
          {unchanged > 0 &&
            (prefersReduced ? (
              <div
                className="h-full bg-muted/50"
                style={{ width: `${unchPct}%` }}
              />
            ) : (
              <m.div
                className="h-full origin-center bg-muted/50"
                style={{ width: `${unchPct}%` }}
                initial={{ scaleX: 0 }}
                whileInView={{ scaleX: 1 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.5, delay: 0.12, ease: BAR_EASE }}
              />
            ))}
          {decliners > 0 &&
            (prefersReduced ? (
              <div
                className="h-full bg-negative"
                style={{ width: `${decPct}%` }}
              />
            ) : (
              <m.div
                className="h-full origin-right bg-negative"
                style={{ width: `${decPct}%` }}
                initial={{ scaleX: 0 }}
                whileInView={{ scaleX: 1 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.65, ease: BAR_EASE }}
              />
            ))}
        </div>

        <dl className="mt-4 grid grid-cols-3 gap-3 text-sm">
          <div>
            <dt className="flex items-center gap-1.5 text-xs text-muted">
              <ArrowUpRight
                className="h-3.5 w-3.5 text-positive"
                aria-hidden="true"
              />
              <span>Advancers</span>
            </dt>
            <dd className="mt-1 text-lg font-semibold text-positive">
              <AnimatedNumber value={advancers} format={INTEGER_FORMAT} />
            </dd>
          </div>
          <div className="text-center">
            <dt className="flex items-center justify-center gap-1.5 text-xs text-muted">
              <Minus className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
              <span>Unchanged</span>
            </dt>
            <dd className="mt-1 text-lg font-semibold text-foreground">
              <AnimatedNumber value={unchanged} format={INTEGER_FORMAT} />
            </dd>
          </div>
          <div className="text-right">
            <dt className="flex items-center justify-end gap-1.5 text-xs text-muted">
              <ArrowDownRight
                className="h-3.5 w-3.5 text-negative"
                aria-hidden="true"
              />
              <span>Decliners</span>
            </dt>
            <dd className="mt-1 text-lg font-semibold text-negative">
              <AnimatedNumber value={decliners} format={INTEGER_FORMAT} />
            </dd>
          </div>
        </dl>
      </GlassCard>
    </section>
  );
}
