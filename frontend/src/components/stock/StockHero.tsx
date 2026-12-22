import {
  ArrowDownRight,
  ArrowLeft,
  ArrowUpRight,
  Minus,
  ShieldAlert,
  ShieldCheck,
  ShieldHalf,
} from "lucide-react";
import Link from "next/link";

import type { ReactNode } from "react";

import { AnimatedNumber } from "@/components/motion/AnimatedNumber";
import { GlassCard } from "@/components/motion/GlassCard";
import { formatPct } from "@/lib/format";

interface StockHeroProps {
  symbol: string;
  sector: string | null;
  lastClose: number | null;
  dayChangePct: number | null;
  signal: string | null;
  confidence: number | null;
  riskRating: string | null;
  asOfDate: string | null;
  actionSlot?: ReactNode;
}

const PRICE_FORMAT: Intl.NumberFormatOptions = {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
};

const CONFIDENCE_FORMAT: Intl.NumberFormatOptions = {
  maximumFractionDigits: 0,
};

function signalStyles(signal: string | null): string {
  const upper = signal?.toUpperCase();
  if (upper === "BUY") {
    return "border-positive/40 bg-positive/[0.06] text-positive dark:bg-positive/10";
  }
  if (upper === "SELL") {
    return "border-negative/40 bg-negative/[0.06] text-negative dark:bg-negative/10";
  }
  if (upper === "HOLD") {
    return "border-accent/40 bg-accent/[0.08] text-accent dark:bg-accent/10";
  }
  return "border-border/80 bg-background/50 text-muted";
}

function riskMeta(rating: string | null) {
  const lower = rating?.toLowerCase();
  if (lower === "low") {
    return {
      Icon: ShieldCheck,
      classes: "border-positive/35 bg-positive/[0.06] text-positive dark:bg-positive/10",
    };
  }
  if (lower === "high") {
    return {
      Icon: ShieldAlert,
      classes: "border-negative/35 bg-negative/[0.06] text-negative dark:bg-negative/10",
    };
  }
  if (lower === "medium") {
    return {
      Icon: ShieldHalf,
      classes: "border-accent/35 bg-accent/[0.08] text-accent dark:bg-accent/10",
    };
  }
  return {
    Icon: ShieldHalf,
    classes: "border-border/80 bg-background/50 text-muted",
  };
}

export function StockHero({
  symbol,
  sector,
  lastClose,
  dayChangePct,
  signal,
  confidence,
  riskRating,
  asOfDate,
  actionSlot,
}: StockHeroProps) {
  const hasChange = dayChangePct !== null && Number.isFinite(dayChangePct);
  const isUp = hasChange && dayChangePct > 0;
  const isDown = hasChange && dayChangePct < 0;
  const ChangeIcon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;
  const directionLabel = isUp ? "up" : isDown ? "down" : "unchanged";
  const changeChipClasses = isUp
    ? "border-positive/35 bg-positive/[0.06] text-positive dark:bg-positive/10"
    : isDown
      ? "border-negative/35 bg-negative/[0.06] text-negative dark:bg-negative/10"
      : "border-border/80 bg-background/50 text-muted";

  const normalizedSignal = signal?.trim().toUpperCase() || null;
  const confidencePct =
    confidence !== null && Number.isFinite(confidence)
      ? confidence <= 1
        ? confidence * 100
        : confidence
      : null;

  const { Icon: RiskIcon, classes: riskClasses } = riskMeta(riskRating);

  return (
    <div>
      <div className="mb-3">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 rounded-full text-xs font-medium text-muted transition-colors hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Back to Markets</span>
        </Link>
      </div>

      <GlassCard className="p-5 sm:p-6">
        <header className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="font-display text-4xl leading-none tracking-tight text-foreground sm:text-5xl lg:text-6xl">
                {symbol}
              </h1>
              {actionSlot}
              {sector && (
                <span className="inline-flex items-center rounded-full border border-border/80 bg-background/50 px-3 py-1 text-xs font-medium text-muted">
                  {sector}
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {normalizedSignal ? (
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-xs font-semibold uppercase tracking-wider ${signalStyles(normalizedSignal)}`}
                >
                  <span>{normalizedSignal}</span>
                  {confidencePct !== null && (
                    <span className="opacity-85">
                      <AnimatedNumber
                        value={confidencePct}
                        format={CONFIDENCE_FORMAT}
                      />
                      %
                    </span>
                  )}
                </span>
              ) : (
                <span className="inline-flex items-center rounded-full border border-border/80 bg-background/50 px-3 py-1 font-mono text-xs font-medium text-muted">
                  No active signal
                </span>
              )}

              {riskRating && (
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${riskClasses}`}
                >
                  <RiskIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{riskRating} risk</span>
                </span>
              )}
            </div>
          </div>

          <div className="flex flex-col items-start gap-2 sm:items-end">
            <p className="font-mono text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">
              {lastClose !== null ? (
                <>
                  <span className="mr-1 text-xl font-normal text-muted">₹</span>
                  <AnimatedNumber value={lastClose} format={PRICE_FORMAT} />
                </>
              ) : (
                <span className="text-muted">—</span>
              )}
            </p>

            <div className="flex flex-wrap items-center gap-2.5">
              {hasChange ? (
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-xs font-medium tabular-nums ${changeChipClasses}`}
                >
                  <ChangeIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span className="sr-only">{directionLabel}</span>
                  <span>{formatPct(dayChangePct)}</span>
                </span>
              ) : (
                <span className="font-mono text-xs text-muted">No daily change</span>
              )}

              {asOfDate && (
                <span className="font-mono text-xs tabular-nums text-muted">
                  As of {asOfDate}
                </span>
              )}
            </div>
          </div>
        </header>
      </GlassCard>
    </div>
  );
}
