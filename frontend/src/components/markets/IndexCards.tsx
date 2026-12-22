"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import { useEffect, useRef, useState } from "react";

import { AnimatedNumber } from "@/components/motion/AnimatedNumber";
import { GlassCard } from "@/components/motion/GlassCard";
import { Pulse } from "@/components/motion/Pulse";
import { formatPct, formatPrice, formatSignedPoints } from "@/lib/format";
import { usePrice, useWsStatus } from "@/stores/price-store";
import type { components } from "@/types/api";

type MarketIndexQuote = components["schemas"]["MarketIndexQuote"];

interface IndexCardsProps {
  indices: MarketIndexQuote[];
  asOf?: string | null;
  loggedIn?: boolean;
}

interface TickFlash {
  id: number;
  direction: "up" | "down";
}

function formatAsOfLabel(ts?: string | null, fallbackDate?: string | null): string {
  const raw = ts || fallbackDate;
  if (!raw) {
    return "Time unavailable";
  }
  const parsed = new Date(raw.includes("T") ? raw : `${raw}T00:00:00+05:30`);
  if (Number.isNaN(parsed.getTime())) {
    return raw;
  }
  return new Intl.DateTimeFormat("en-IN", {
    dateStyle: "medium",
    ...(raw.includes("T") ? { timeStyle: "short" } : {}),
    timeZone: "Asia/Kolkata",
  }).format(parsed);
}

function formatQuoteTimeIST(parsedMs: number): string {
  return new Intl.DateTimeFormat("en-IN", {
    timeStyle: "short",
    timeZone: "Asia/Kolkata",
  }).format(new Date(parsedMs));
}

function formatShortAge(seconds: number): string {
  if (seconds < 60) {
    return `${seconds}s ago`;
  }
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return `${minutes}m ago`;
  }
  return `${Math.floor(minutes / 60)}h ago`;
}

function formatQuoteStatus(
  ts: string,
  nowMs: number,
  receivedAt?: number
): string {
  const parsed = Date.parse(ts);
  if (Number.isNaN(parsed)) {
    return `As of ${ts}`;
  }
  const quoteAgeSeconds = Math.max(0, Math.floor((nowMs - parsed) / 1000));
  if (quoteAgeSeconds >= 3600) {
    return `As of ${formatAsOfLabel(ts)} IST`;
  }

  const timeLabel = `${formatQuoteTimeIST(parsed)} IST`;
  const hasReceivedAt = receivedAt !== undefined && Number.isFinite(receivedAt);
  const checkedSeconds = hasReceivedAt
    ? Math.max(0, Math.floor((nowMs - receivedAt) / 1000))
    : null;

  if (quoteAgeSeconds < 120) {
    // Use receivedAt so the timer resets on every 15s tick even while yfinance's
    // 1m bar timestamp stays pinned to the start of the minute.
    const ageSeconds = checkedSeconds ?? quoteAgeSeconds;
    return `Quote ${timeLabel} · updated ${formatShortAge(ageSeconds)}`;
  }

  const delayMinutes = Math.floor(quoteAgeSeconds / 60);
  if (checkedSeconds !== null) {
    return `Quote ${timeLabel} (${delayMinutes}m delayed) · updated ${formatShortAge(checkedSeconds)}`;
  }
  return `Quote ${timeLabel} (${delayMinutes}m delayed)`;
}

function StatusBadge({ loggedIn }: { loggedIn: boolean }) {
  const wsStatus = useWsStatus();

  if (!loggedIn || wsStatus === "auth_failed") {
    return (
      <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-border/80 bg-background/50 px-2.5 py-0.5 text-[11px] font-medium text-muted">
        Log in for live updates
      </span>
    );
  }

  if (wsStatus === "open") {
    return (
      <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-positive/40 bg-positive/[0.06] px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-positive dark:bg-positive/10">
        <Pulse colorClassName="bg-positive" />
        Live
      </span>
    );
  }

  return (
    <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-accent/40 bg-accent/[0.08] px-2.5 py-0.5 text-[11px] font-medium text-accent dark:bg-accent/10">
      Reconnecting...
    </span>
  );
}

function IndexCard({
  index,
  asOf,
  loggedIn,
}: {
  index: MarketIndexQuote;
  asOf?: string | null;
  loggedIn: boolean;
}) {
  const liveTick = usePrice(index.symbol);
  const prefersReduced = useReducedMotion();
  const prevPriceRef = useRef<number | null>(null);
  const flashSeqRef = useRef(0);
  const [tickFlash, setTickFlash] = useState<TickFlash | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const livePrice = liveTick?.price;
  const liveTs = liveTick?.ts ?? null;
  const liveReceivedAt = liveTick?.receivedAt;

  useEffect(() => {
    if (livePrice === undefined) {
      return;
    }
    const previous = prevPriceRef.current;
    prevPriceRef.current = livePrice;
    if (previous === null || previous === livePrice || prefersReduced) {
      return;
    }
    const direction: "up" | "down" = livePrice > previous ? "up" : "down";
    const id = ++flashSeqRef.current;
    const startTimer = setTimeout(() => setTickFlash({ id, direction }), 0);
    const clearTimer = setTimeout(() => {
      setTickFlash((current) => (current?.id === id ? null : current));
    }, 800);
    return () => {
      clearTimeout(startTimer);
      clearTimeout(clearTimer);
    };
  }, [livePrice, prefersReduced]);

  useEffect(() => {
    if (!liveTs) {
      return;
    }
    const interval = setInterval(() => {
      setNowMs(Date.now());
    }, 1000);
    return () => {
      clearInterval(interval);
    };
  }, [liveTs]);

  const displayPrice = livePrice ?? index.price;
  const displayChange =
    livePrice !== undefined ? displayPrice - index.prev_close : index.change;
  const displayChangePct =
    livePrice !== undefined && index.prev_close !== 0
      ? (displayChange / index.prev_close) * 100
      : index.change_pct;

  const isUp = displayChange > 0;
  const isDown = displayChange < 0;
  const toneClass = isUp
    ? "text-positive"
    : isDown
      ? "text-negative"
      : "text-muted";
  const Icon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;
  const directionLabel = isUp ? "up" : isDown ? "down" : "unchanged";

  return (
    <article>
      <GlassCard className="h-full overflow-hidden p-5" hoverLift>
        {tickFlash && !prefersReduced && (
          <m.div
            key={tickFlash.id}
            aria-hidden="true"
            initial={{ opacity: 0.9 }}
            animate={{ opacity: 0 }}
            transition={{ duration: 0.75, ease: "easeOut" }}
            className={
              tickFlash.direction === "up"
                ? "pointer-events-none absolute inset-0 rounded-[inherit] bg-[radial-gradient(ellipse_at_top,rgb(var(--positive)/0.2),transparent_72%)] shadow-[inset_0_0_0_1px_rgb(var(--positive)/0.55),inset_0_0_24px_rgb(var(--positive)/0.16)]"
                : "pointer-events-none absolute inset-0 rounded-[inherit] bg-[radial-gradient(ellipse_at_top,rgb(var(--negative)/0.2),transparent_72%)] shadow-[inset_0_0_0_1px_rgb(var(--negative)/0.55),inset_0_0_24px_rgb(var(--negative)/0.16)]"
            }
          />
        )}

        <div className="relative z-[1]">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold tracking-tight text-foreground">
                {index.name}
              </h2>
              <p className="mt-0.5 font-mono text-xs text-muted">
                {index.symbol}
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <StatusBadge loggedIn={loggedIn} />
              <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-border/80 bg-background/50 px-2 py-0.5 text-[11px] font-medium text-muted">
                Delayed
              </span>
            </div>
          </div>

          <p className="mt-4 text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">
            <AnimatedNumber value={displayPrice} format={formatPrice} />
          </p>

          <div
            className={`mt-2 flex items-center gap-1.5 font-mono text-sm font-medium tabular-nums ${toneClass}`}
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="sr-only">{directionLabel}</span>
            <span>
              {formatSignedPoints(displayChange)} ({formatPct(displayChangePct)})
            </span>
          </div>

          <p className="mt-4 font-mono text-xs tabular-nums text-muted">
            {liveTs
              ? formatQuoteStatus(liveTs, nowMs, liveReceivedAt)
              : `As of ${formatAsOfLabel(index.ts, asOf)} IST`}
          </p>
        </div>
      </GlassCard>
    </article>
  );
}

export function IndexCards({
  indices,
  asOf,
  loggedIn = false,
}: IndexCardsProps) {
  if (indices.length === 0) {
    return (
      <section aria-label="Benchmark indices">
        <GlassCard className="p-5 text-sm text-muted">
          Benchmark index quotes are temporarily unavailable.
        </GlassCard>
      </section>
    );
  }

  return (
    <section
      aria-label="Benchmark indices"
      className="grid gap-4 sm:grid-cols-2"
    >
      {indices.map((index) => (
        <IndexCard
          key={index.symbol}
          index={index}
          asOf={asOf}
          loggedIn={loggedIn}
        />
      ))}
    </section>
  );
}
