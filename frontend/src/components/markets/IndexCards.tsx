"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { formatPct, formatPrice, formatSignedPoints } from "@/lib/format";
import { usePrice, useWsStatus } from "@/stores/price-store";
import type { components } from "@/types/api";

type MarketIndexQuote = components["schemas"]["MarketIndexQuote"];

interface IndexCardsProps {
  indices: MarketIndexQuote[];
  asOf?: string | null;
  loggedIn?: boolean;
}

function formatAsOfLabel(ts?: string | null, fallbackDate?: string | null): string {
  const raw = ts || fallbackDate;
  if (!raw) {
    return "Time unavailable";
  }
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) {
    return raw;
  }
  return new Intl.DateTimeFormat("en-IN", {
    dateStyle: "medium",
    ...(raw.includes("T") ? { timeStyle: "short" } : {}),
    timeZone: "Asia/Kolkata",
  }).format(parsed);
}

function formatRelativeAge(ts: string, nowMs: number): string {
  const parsed = Date.parse(ts);
  if (Number.isNaN(parsed)) {
    return `As of ${ts}`;
  }
  const seconds = Math.max(0, Math.floor((nowMs - parsed) / 1000));
  if (seconds < 60) {
    return `updated ${seconds}s ago`;
  }
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return `updated ${minutes}m ago`;
  }
  return `As of ${formatAsOfLabel(ts)} IST`;
}

function StatusBadge({ loggedIn }: { loggedIn: boolean }) {
  const wsStatus = useWsStatus();

  if (!loggedIn || wsStatus === "auth_failed") {
    return (
      <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-border px-2 py-0.5 text-[11px] font-medium text-muted">
        Log in for live updates
      </span>
    );
  }

  if (wsStatus === "open") {
    return (
      <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-positive/40 bg-positive/10 px-2 py-0.5 text-[11px] font-medium text-positive">
        <span className="h-1.5 w-1.5 rounded-full bg-positive" aria-hidden="true" />
        Live
      </span>
    );
  }

  return (
    <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">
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
  const prevPriceRef = useRef<number | null>(null);
  const [flash, setFlash] = useState<"up" | "down" | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const livePrice = liveTick?.price;
  const liveTs = liveTick?.ts ?? null;

  useEffect(() => {
    if (livePrice === undefined) {
      return;
    }
    const previous = prevPriceRef.current;
    prevPriceRef.current = livePrice;
    if (previous === null || previous === livePrice) {
      return;
    }
    const direction: "up" | "down" = livePrice > previous ? "up" : "down";
    const startTimer = setTimeout(() => setFlash(direction), 0);
    const clearTimer = setTimeout(() => setFlash(null), 650);
    return () => {
      clearTimeout(startTimer);
      clearTimeout(clearTimer);
    };
  }, [livePrice]);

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
  const displayChange = livePrice !== undefined ? displayPrice - index.prev_close : index.change;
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

  const flashClass =
    flash === "up"
      ? "bg-positive/10 border-positive/50"
      : flash === "down"
        ? "bg-negative/10 border-negative/50"
        : "bg-card border-border";

  return (
    <article
      className={`rounded-xl border p-5 shadow-sm motion-safe:transition-colors motion-safe:duration-500 ${flashClass}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            {index.name}
          </h2>
          <p className="mt-0.5 text-xs text-muted">{index.symbol}</p>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <StatusBadge loggedIn={loggedIn} />
          <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-border px-2 py-0.5 text-[11px] font-medium text-muted">
            Delayed
          </span>
        </div>
      </div>

      <p className="mt-3 text-3xl font-semibold tabular-nums tracking-tight text-foreground">
        {formatPrice(displayPrice)}
      </p>

      <div
        className={`mt-1.5 flex items-center gap-1.5 text-sm font-medium tabular-nums ${toneClass}`}
      >
        <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
        <span className="sr-only">{directionLabel}</span>
        <span>
          {formatSignedPoints(displayChange)} ({formatPct(displayChangePct)})
        </span>
      </div>

      <p className="mt-3 text-xs text-muted tabular-nums">
        {liveTs
          ? formatRelativeAge(liveTs, nowMs)
          : `As of ${formatAsOfLabel(index.ts, asOf)} IST`}
      </p>
    </article>
  );
}

export function IndexCards({ indices, asOf, loggedIn = false }: IndexCardsProps) {
  if (indices.length === 0) {
    return (
      <section aria-label="Benchmark indices">
        <div className="rounded-xl border border-border bg-card p-5 text-sm text-muted shadow-sm">
          Benchmark index quotes are temporarily unavailable.
        </div>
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
