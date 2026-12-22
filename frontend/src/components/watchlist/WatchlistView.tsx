"use client";

import {
  ArrowDownRight,
  ArrowUpRight,
  Minus,
  Star,
  Trash2,
} from "lucide-react";
import Link from "next/link";

import { LivePriceProvider } from "@/components/markets/LivePriceProvider";
import { AnimatedNumber } from "@/components/motion/AnimatedNumber";
import { GlassCard } from "@/components/motion/GlassCard";
import { Pulse } from "@/components/motion/Pulse";
import { AlertsSection } from "@/components/watchlist/AlertsSection";
import type { AlertsListResponse } from "@/lib/alerts/cache";
import { formatPct, formatPrice } from "@/lib/format";
import type {
  WatchlistQuoteItem,
  WatchlistQuotesResponse,
} from "@/lib/watchlist/cache";
import { useToggleWatchlist, useWatchlist } from "@/lib/watchlist/hooks";
import { usePrice, useWsStatus } from "@/stores/price-store";

// Backend enforces WS_MAX_SYMBOLS_PER_CLIENT = 10 per WebSocket connection,
// so we subscribe live quotes for the first 10 visible symbols only.
const MAX_LIVE_WS_SYMBOLS = 10;

function signalChipClasses(signal?: string | null): string {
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

function WatchlistCard({
  item,
  liveSubscribed,
}: {
  item: WatchlistQuoteItem;
  liveSubscribed: boolean;
}) {
  const liveTick = usePrice(item.symbol);
  const wsStatus = useWsStatus();
  const toggle = useToggleWatchlist(item.symbol, item);

  const livePrice = liveTick?.price;
  const displayPrice = livePrice ?? item.close ?? null;
  const hasChange =
    item.day_change_pct !== null &&
    item.day_change_pct !== undefined &&
    Number.isFinite(item.day_change_pct);
  const isUp = hasChange && (item.day_change_pct as number) > 0;
  const isDown = hasChange && (item.day_change_pct as number) < 0;
  const ChangeIcon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;
  const directionLabel = isUp ? "up" : isDown ? "down" : "unchanged";
  const changeTone = isUp
    ? "border-positive/35 bg-positive/[0.06] text-positive dark:bg-positive/10"
    : isDown
      ? "border-negative/35 bg-negative/[0.06] text-negative dark:bg-negative/10"
      : "border-border/80 bg-background/50 text-muted";

  const normalizedSignal = item.signal?.trim().toUpperCase() || null;
  const isLiveOpen = liveSubscribed && wsStatus === "open";

  return (
    <article>
      <GlassCard className="flex h-full flex-col justify-between p-5" hoverLift>
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <Link
                href={`/stocks/${encodeURIComponent(item.symbol)}`}
                className="rounded-sm font-mono text-lg font-semibold tracking-tight text-foreground transition-colors hover:text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                {item.symbol}
              </Link>
              {isLiveOpen && (
                <span
                  title="Live delayed quote"
                  className="inline-flex items-center gap-1 rounded-full border border-positive/35 bg-positive/[0.06] px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-positive"
                >
                  <Pulse colorClassName="bg-positive" />
                  Live
                </span>
              )}
            </div>
            <p className="mt-0.5 truncate text-xs text-muted">
              {item.sector ?? "NSE Equity"}
            </p>
          </div>

          <button
            type="button"
            onClick={() => toggle.mutate("remove")}
            aria-label={`Remove ${item.symbol} from watchlist`}
            title={`Remove ${item.symbol}`}
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-border/70 bg-background/50 text-muted transition-colors hover:border-negative/50 hover:bg-negative/10 hover:text-negative focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <Trash2 className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-5 flex items-end justify-between gap-3">
          <div>
            <p className="font-mono text-2xl font-semibold tracking-tight text-foreground tabular-nums">
              {displayPrice !== null ? (
                <AnimatedNumber value={displayPrice} format={formatPrice} />
              ) : (
                <span className="text-muted">—</span>
              )}
            </p>
            <div className="mt-1.5 flex items-center gap-2">
              {hasChange ? (
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-xs font-medium tabular-nums ${changeTone}`}
                >
                  <ChangeIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span className="sr-only">{directionLabel}</span>
                  <span>{formatPct(item.day_change_pct as number)}</span>
                </span>
              ) : (
                <span className="font-mono text-xs text-muted">No change data</span>
              )}
            </div>
          </div>

          <div className="flex flex-col items-end gap-1.5">
            {normalizedSignal ? (
              <span
                className={`inline-flex items-center rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider ${signalChipClasses(normalizedSignal)}`}
              >
                {normalizedSignal}
              </span>
            ) : (
              <span className="inline-flex items-center rounded-full border border-border/70 bg-background/40 px-2.5 py-0.5 font-mono text-[11px] text-muted">
                No signal
              </span>
            )}
            {item.risk_rating && (
              <span className="text-[11px] text-muted">{item.risk_rating} risk</span>
            )}
          </div>
        </div>

        <div className="mt-4 border-t border-border/60 pt-3">
          <Link
            href={`/stocks/${encodeURIComponent(item.symbol)}`}
            className="text-xs font-medium text-accent transition-opacity hover:opacity-80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            View chart & analysis →
          </Link>
        </div>
      </GlassCard>
    </article>
  );
}

export function WatchlistSkeleton() {
  return (
    <div
      className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
      aria-busy="true"
      aria-label="Loading watchlist"
    >
      {[0, 1, 2].map((idx) => (
        <GlassCard key={idx} className="p-5">
          <div className="flex items-start justify-between">
            <div className="space-y-2">
              <div className="h-5 w-24 animate-pulse rounded bg-border/60 motion-reduce:animate-none" />
              <div className="h-3.5 w-16 animate-pulse rounded bg-border/40 motion-reduce:animate-none" />
            </div>
            <div className="h-10 w-10 animate-pulse rounded-full bg-border/40 motion-reduce:animate-none" />
          </div>
          <div className="mt-6 flex items-end justify-between">
            <div className="h-7 w-28 animate-pulse rounded bg-border/60 motion-reduce:animate-none" />
            <div className="h-5 w-14 animate-pulse rounded-full bg-border/45 motion-reduce:animate-none" />
          </div>
        </GlassCard>
      ))}
    </div>
  );
}

function WatchlistEmptyState() {
  return (
    <GlassCard className="flex flex-col items-center px-6 py-14 text-center">
      <div className="relative flex h-16 w-16 items-center justify-center rounded-full border border-accent/40 bg-accent/10 shadow-[0_0_40px_-8px_rgb(var(--accent)/0.55)]">
        <Star className="h-7 w-7 text-accent" aria-hidden="true" />
      </div>
      <h2 className="mt-5 font-display text-3xl tracking-tight text-foreground">
        Your watchlist is <span className="italic text-accent">empty</span>
      </h2>
      <p className="mt-2 max-w-md text-sm text-muted">
        Add stocks from the screener or a stock page to track prices, daily moves,
        and pre-computed signals across devices.
      </p>
      <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
        <Link
          href="/screener"
          className="inline-flex items-center rounded-full bg-accent px-5 py-2.5 text-sm font-medium text-accent-foreground shadow-sm transition-opacity hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        >
          Browse Screener
        </Link>
        <Link
          href="/"
          className="inline-flex items-center rounded-full border border-border bg-card/80 px-5 py-2.5 text-sm font-medium text-foreground transition-colors hover:border-accent/50 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        >
          Explore Markets
        </Link>
      </div>
    </GlassCard>
  );
}

export function WatchlistView({
  initialData,
  initialAlerts,
}: {
  initialData?: WatchlistQuotesResponse;
  initialAlerts?: AlertsListResponse;
}) {
  const { data, isLoading, isError, error, refetch } = useWatchlist({
    initialData,
  });

  const items = data?.items ?? [];
  const liveSymbols = items
    .slice(0, MAX_LIVE_WS_SYMBOLS)
    .map((item) => item.symbol);
  const liveSet = new Set(liveSymbols);

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent">
            Saved symbols · Synced
          </p>
          <h1 className="font-display text-4xl leading-none tracking-tight text-foreground sm:text-5xl">
            Watch<span className="italic text-accent">list</span>
          </h1>
          <p className="text-sm text-muted">
            Track your saved NIFTY 50 stocks with delayed live quotes and signals.
          </p>
        </div>
        {data && data.count > 0 && (
          <p className="font-mono text-xs tabular-nums text-muted">
            {data.count} / 50 saved
            {data.count > MAX_LIVE_WS_SYMBOLS
              ? ` · live stream on first ${MAX_LIVE_WS_SYMBOLS}`
              : ""}
          </p>
        )}
      </header>

      {isError && !data ? (
        <GlassCard className="flex flex-wrap items-center justify-between gap-3 p-6 text-sm text-muted">
          <span>{error?.message || "Unable to load your watchlist right now."}</span>
          <button
            type="button"
            onClick={() => void refetch()}
            className="rounded-full border border-border bg-card px-4 py-1.5 text-xs font-medium text-foreground transition-colors hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            Retry
          </button>
        </GlassCard>
      ) : isLoading ? (
        <WatchlistSkeleton />
      ) : items.length === 0 ? (
        <WatchlistEmptyState />
      ) : (
        <LivePriceProvider loggedIn symbols={liveSymbols}>
          <section
            aria-label="Watched stocks"
            className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
          >
            {items.map((item) => (
              <WatchlistCard
                key={item.symbol}
                item={item}
                liveSubscribed={liveSet.has(item.symbol)}
              />
            ))}
          </section>
        </LivePriceProvider>
      )}

      <AlertsSection initialData={initialAlerts} />
    </div>
  );
}
