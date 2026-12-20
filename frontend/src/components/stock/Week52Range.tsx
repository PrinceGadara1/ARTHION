"use client";

import { m, useReducedMotion } from "motion/react";

import { formatPrice } from "@/lib/format";

interface Week52RangeProps {
  low: number | null | undefined;
  high: number | null | undefined;
  position: number | null | undefined;
  currentPrice?: number | null;
}

const EASE = [0.22, 1, 0.36, 1] as const;

export function Week52Range({
  low,
  high,
  position,
  currentPrice,
}: Week52RangeProps) {
  const prefersReduced = useReducedMotion();

  const hasBounds =
    low !== null &&
    low !== undefined &&
    Number.isFinite(low) &&
    high !== null &&
    high !== undefined &&
    Number.isFinite(high) &&
    high >= low;

  if (!hasBounds) {
    return (
      <div className="space-y-2 border-t border-border/50 pt-4">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-medium uppercase tracking-wider text-muted">
            52-week range
          </h3>
          <span
            title="Not reported by the data source"
            className="font-mono text-xs text-muted"
          >
            N/A
          </span>
        </div>
        <div className="h-2 w-full rounded-full bg-foreground/[0.06]" />
      </div>
    );
  }

  const hasPosition =
    position !== null && position !== undefined && Number.isFinite(position);
  const ratio = hasPosition ? Math.max(0, Math.min(1, position)) : null;
  const pct = ratio !== null ? ratio * 100 : 0;

  let belowHighText: string | null = null;
  if (high > 0) {
    const refPrice =
      currentPrice !== null &&
      currentPrice !== undefined &&
      Number.isFinite(currentPrice)
        ? currentPrice
        : ratio !== null
          ? low + ratio * (high - low)
          : null;
    if (refPrice !== null) {
      const belowPct = ((high - refPrice) / high) * 100;
      belowHighText =
        belowPct <= 0.05
          ? "At 52-week high"
          : `${belowPct.toFixed(1)}% below high`;
    }
  }

  return (
    <div className="space-y-2.5 border-t border-border/50 pt-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-xs font-medium uppercase tracking-wider text-muted">
          52-week range
        </h3>
        {belowHighText ? (
          <span className="font-mono text-xs tabular-nums text-muted">
            {belowHighText}
          </span>
        ) : (
          <span
            title="Not reported by the data source"
            className="font-mono text-xs text-muted"
          >
            Position N/A
          </span>
        )}
      </div>

      <div className="px-1.5 py-1">
        <div
          className="relative h-2 w-full rounded-full bg-foreground/[0.08]"
          role="img"
          aria-label={
            ratio !== null
              ? `52-week price range from ${formatPrice(low)} to ${formatPrice(high)}, currently at ${Math.round(pct)} percent of range${belowHighText ? `, ${belowHighText}` : ""}.`
              : `52-week price range from ${formatPrice(low)} to ${formatPrice(high)}.`
          }
        >
          <div className="absolute inset-0 rounded-full bg-gradient-to-r from-negative/45 via-accent/45 to-positive/55" />
          {ratio !== null &&
            (prefersReduced ? (
              <div
                className="pointer-events-none absolute inset-y-0 left-0 w-full"
                style={{ transform: `translateX(${pct}%)` }}
              >
                <span className="absolute left-0 top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-accent shadow-md ring-2 ring-accent/30" />
              </div>
            ) : (
              <m.div
                className="pointer-events-none absolute inset-y-0 left-0 w-full"
                initial={{ x: "0%" }}
                animate={{ x: `${pct}%` }}
                transition={{ duration: 0.75, ease: EASE }}
              >
                <span className="absolute left-0 top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-accent shadow-md ring-2 ring-accent/30" />
              </m.div>
            ))}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-muted">
        <span>
          Low <span className="text-foreground/85">₹{formatPrice(low)}</span>
        </span>
        <span>
          High <span className="text-foreground/85">₹{formatPrice(high)}</span>
        </span>
      </div>
    </div>
  );
}
