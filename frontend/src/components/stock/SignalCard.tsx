"use client";

import { useQuery } from "@tanstack/react-query";
import { AlertCircle, Clock, Lock, RefreshCw, ShieldAlert } from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import Link from "next/link";
import { useMemo } from "react";

import { GlassCard } from "@/components/motion/GlassCard";
import { ShapWaterfall } from "@/components/stock/ShapWaterfall";
import { SignalTeaser } from "@/components/stock/SignalTeaser";
import { parseDrivers } from "@/lib/shap";
import type { components } from "@/types/api";

type StockSignalResponse = components["schemas"]["StockSignalResponse"];

interface SignalCardProps {
  symbol: string;
  loggedIn: boolean;
}

class SignalFetchError extends Error {
  public readonly status: number;
  public readonly retryAfter: string | null;

  constructor(status: number, message: string, retryAfter: string | null = null) {
    super(message);
    this.name = "SignalFetchError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

const EASE = [0.22, 1, 0.36, 1] as const;

const IST_RESET_FMT = new Intl.DateTimeFormat("en-IN", {
  timeZone: "Asia/Kolkata",
  day: "numeric",
  month: "short",
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

function formatResetTime(retryAfter: string | null): string {
  if (retryAfter) {
    const trimmed = retryAfter.trim();
    if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
      const seconds = Number(trimmed);
      if (Number.isFinite(seconds) && seconds >= 0) {
        const resetDate = new Date(Date.now() + seconds * 1000);
        return `${IST_RESET_FMT.format(resetDate)} IST`;
      }
    } else {
      const parsedMs = Date.parse(trimmed);
      if (!Number.isNaN(parsedMs)) {
        return `${IST_RESET_FMT.format(new Date(parsedMs))} IST`;
      }
    }
  }
  return "12:00 AM IST (next day)";
}

function clamp01(value: number | null | undefined): number {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${(clamp01(value) * 100).toFixed(digits)}%`;
}

function signalTone(signal: string): {
  text: string;
  stroke: string;
  bgSoft: string;
} {
  const upper = signal.trim().toUpperCase();
  if (upper === "BUY") {
    return {
      text: "text-positive",
      stroke: "rgb(var(--positive))",
      bgSoft: "bg-positive/10 border-positive/30",
    };
  }
  if (upper === "SELL") {
    return {
      text: "text-negative",
      stroke: "rgb(var(--negative))",
      bgSoft: "bg-negative/10 border-negative/30",
    };
  }
  return {
    text: "text-accent",
    stroke: "rgb(var(--accent))",
    bgSoft: "bg-accent/10 border-accent/30",
  };
}

function riskChipClasses(rating: string | null | undefined): string {
  const lower = (rating ?? "").trim().toLowerCase();
  if (lower === "low") {
    return "border-positive/30 bg-positive/10 text-positive";
  }
  if (lower === "medium") {
    return "border-accent/35 bg-accent/10 text-accent";
  }
  if (lower === "high") {
    return "border-negative/30 bg-negative/10 text-negative";
  }
  return "border-border/70 bg-background/50 text-muted";
}

async function fetchSignal(symbol: string): Promise<StockSignalResponse> {
  const response = await fetch(
    `/api/stocks/${encodeURIComponent(symbol)}/signal`,
    {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
      cache: "no-store",
    }
  );

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { error?: unknown };
      if (typeof body?.error === "string" && body.error.trim().length > 0) {
        message = body.error;
      }
    } catch {
      // Keep status fallback when response body is not JSON.
    }
    throw new SignalFetchError(
      response.status,
      message,
      response.headers.get("retry-after")
    );
  }

  return (await response.json()) as StockSignalResponse;
}

function ConfidenceArc({
  confidence,
  strokeColor,
}: {
  confidence: number | null | undefined;
  strokeColor: string;
}) {
  const prefersReduced = useReducedMotion();
  const radius = 42;
  const circumference = 2 * Math.PI * radius;
  const ratio = clamp01(confidence);
  const targetOffset = circumference * (1 - ratio);
  const displayPct =
    confidence === null ||
    confidence === undefined ||
    !Number.isFinite(confidence)
      ? "—"
      : `${Math.round(ratio * 100)}%`;

  return (
    <div
      className="relative inline-flex h-[108px] w-[108px] shrink-0 items-center justify-center"
      role="img"
      aria-label={`Model confidence ${displayPct}`}
    >
      <svg viewBox="0 0 108 108" aria-hidden="true" className="h-full w-full -rotate-90">
        <circle
          cx="54"
          cy="54"
          r={radius}
          fill="none"
          stroke="rgb(var(--foreground) / 0.08)"
          strokeWidth="8"
        />
        {prefersReduced ? (
          <circle
            cx="54"
            cy="54"
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={targetOffset}
          />
        ) : (
          <m.circle
            cx="54"
            cy="54"
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: targetOffset }}
            transition={{ duration: 0.85, ease: EASE }}
          />
        )}
      </svg>
      <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
        <span className="font-mono text-xl font-semibold tabular-nums text-foreground">
          {displayPct}
        </span>
        <span className="text-[10px] uppercase tracking-wider text-muted">
          Conf.
        </span>
      </div>
    </div>
  );
}

function ProbabilityBars({
  pBuy,
  pHold,
  pSell,
}: {
  pBuy: number | null | undefined;
  pHold: number | null | undefined;
  pSell: number | null | undefined;
}) {
  const prefersReduced = useReducedMotion();
  const rows = [
    { label: "Buy", value: pBuy, barClass: "bg-positive", textClass: "text-positive" },
    { label: "Hold", value: pHold, barClass: "bg-accent", textClass: "text-accent" },
    { label: "Sell", value: pSell, barClass: "bg-negative", textClass: "text-negative" },
  ];

  return (
    <div className="space-y-2.5" aria-label="Calibrated signal probabilities">
      {rows.map((row, idx) => {
        const ratio = clamp01(row.value);
        return (
          <div key={row.label} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-foreground/90">{row.label}</span>
              <span className={`font-mono tabular-nums ${row.textClass}`}>
                {formatPct(row.value)}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-foreground/[0.07]">
              {prefersReduced ? (
                <div
                  className={`h-full w-full origin-left rounded-full ${row.barClass}`}
                  style={{ transform: `scaleX(${ratio})` }}
                />
              ) : (
                <m.div
                  className={`h-full w-full origin-left rounded-full ${row.barClass}`}
                  initial={{ scaleX: 0 }}
                  animate={{ scaleX: ratio }}
                  transition={{
                    duration: 0.55,
                    delay: 0.1 + idx * 0.08,
                    ease: EASE,
                  }}
                />
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function SignalSkeleton() {
  return (
    <GlassCard className="p-6" aria-busy="true" aria-label="Loading signal">
      <div className="flex items-center justify-between gap-4">
        <div className="h-5 w-32 animate-pulse rounded bg-foreground/10" />
        <div className="h-5 w-20 animate-pulse rounded-full bg-foreground/10" />
      </div>
      <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
        <div className="space-y-5">
          <div className="flex items-center gap-5">
            <div className="h-[108px] w-[108px] shrink-0 animate-pulse rounded-full bg-foreground/10" />
            <div className="space-y-3">
              <div className="h-12 w-32 animate-pulse rounded bg-foreground/10" />
              <div className="h-6 w-28 animate-pulse rounded-full bg-foreground/10" />
            </div>
          </div>
          <div className="space-y-3">
            <div className="h-4 w-full animate-pulse rounded bg-foreground/10" />
            <div className="h-4 w-full animate-pulse rounded bg-foreground/10" />
            <div className="h-4 w-full animate-pulse rounded bg-foreground/10" />
          </div>
          <div className="h-10 w-full animate-pulse rounded bg-foreground/10" />
        </div>
        <div className="space-y-4">
          <div className="h-4 w-44 animate-pulse rounded bg-foreground/10" />
          <div className="h-48 w-full animate-pulse rounded-xl bg-foreground/10" />
        </div>
      </div>
    </GlassCard>
  );
}

export function SignalCard({ symbol, loggedIn }: SignalCardProps) {
  const loginHref = `/login?next=${encodeURIComponent(`/stocks/${symbol}`)}`;

  const query = useQuery<StockSignalResponse, SignalFetchError>({
    queryKey: ["signal", symbol],
    queryFn: () => fetchSignal(symbol),
    enabled: loggedIn,
    staleTime: 5 * 60 * 1000,
    retry: (failureCount, error) => {
      if (
        error instanceof SignalFetchError &&
        (error.status === 401 || error.status === 429)
      ) {
        return false;
      }
      return failureCount < 2;
    },
  });

  const drivers = useMemo(
    () => parseDrivers(query.data?.drivers),
    [query.data?.drivers]
  );

  if (!loggedIn) {
    return <SignalTeaser loginHref={loginHref} />;
  }

  if (query.isPending) {
    return <SignalSkeleton />;
  }

  if (query.isError) {
    const err = query.error;
    if (err.status === 429) {
      const resetLabel = formatResetTime(err.retryAfter);
      return (
        <GlassCard className="p-6" role="alert">
          <div className="flex items-start gap-3">
            <ShieldAlert
              className="mt-0.5 h-5 w-5 shrink-0 text-accent"
              aria-hidden="true"
            />
            <div className="space-y-1.5">
              <h2 className="text-sm font-semibold tracking-tight text-foreground">
                Daily signal limit reached
              </h2>
              <p className="text-sm text-muted">
                You have used your daily free-tier signal views. Your quota
                resets at{" "}
                <span className="font-mono font-medium tabular-nums text-foreground">
                  {resetLabel}
                </span>
                .
              </p>
            </div>
          </div>
        </GlassCard>
      );
    }

    if (err.status === 401) {
      return (
        <GlassCard className="p-6" role="alert">
          <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
            <div className="flex items-start gap-3">
              <Lock
                className="mt-0.5 h-5 w-5 shrink-0 text-muted"
                aria-hidden="true"
              />
              <div>
                <h2 className="text-sm font-semibold tracking-tight text-foreground">
                  Session expired
                </h2>
                <p className="mt-1 text-sm text-muted">
                  Please log in again to load the latest trading signal for{" "}
                  {symbol}.
                </p>
              </div>
            </div>
            <Link
              href={loginHref}
              className="inline-flex shrink-0 items-center gap-2 rounded-full bg-accent px-4 py-2 text-sm font-medium text-accent-foreground transition-transform duration-150 hover:scale-[1.02] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              Log in to see the signal
            </Link>
          </div>
        </GlassCard>
      );
    }

    return (
      <GlassCard className="p-6" role="alert">
        <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
          <div className="flex items-start gap-3">
            <AlertCircle
              className="mt-0.5 h-5 w-5 shrink-0 text-negative"
              aria-hidden="true"
            />
            <div>
              <h2 className="text-sm font-semibold tracking-tight text-foreground">
                Unable to load trading signal
              </h2>
              <p className="mt-1 text-sm text-muted">{err.message}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => query.refetch()}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-border/80 bg-background/60 px-4 py-2 text-xs font-medium text-foreground transition-colors hover:border-accent/60 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry
          </button>
        </div>
      </GlassCard>
    );
  }

  const data = query.data;
  const signalWord = data.signal.trim().toUpperCase();
  const tone = signalTone(signalWord);
  const riskLabel = data.risk_rating ?? "Unknown";
  const hasRiskScore =
    data.risk_score !== null &&
    data.risk_score !== undefined &&
    Number.isFinite(data.risk_score);

  return (
    <GlassCard className="p-6">
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            Signal
          </h2>
          <span className="rounded-full border border-border/70 bg-background/50 px-2 py-0.5 font-mono text-[11px] tabular-nums text-muted">
            {data.horizon_days}d horizon
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {data.is_stale && (
            <span
              title="This signal is older than the latest trading session."
              className="inline-flex items-center gap-1 rounded-full border border-accent/40 bg-accent/15 px-2.5 py-0.5 font-mono text-[11px] uppercase tracking-wider text-accent"
            >
              <Clock className="h-3 w-3" aria-hidden="true" />
              Stale
            </span>
          )}
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${riskChipClasses(
              data.risk_rating
            )}`}
          >
            <span>{riskLabel} Risk</span>
            {hasRiskScore && (
              <span className="font-mono tabular-nums opacity-90">
                {(data.risk_score as number).toFixed(1)}
              </span>
            )}
          </span>
        </div>
      </div>

      {/* Main content */}
      <div className="mt-5 grid gap-7 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] lg:items-start">
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-5">
            <ConfidenceArc
              confidence={data.confidence}
              strokeColor={tone.stroke}
            />
            <div>
              <p className="text-[11px] uppercase tracking-wider text-muted">
                Model verdict
              </p>
              <p
                className={`mt-0.5 font-display text-5xl leading-none tracking-tight sm:text-6xl ${tone.text}`}
              >
                {signalWord}
              </p>
            </div>
          </div>

          <ProbabilityBars
            pBuy={data.p_buy}
            pHold={data.p_hold}
            pSell={data.p_sell}
          />

          {data.explanation && (
            <p className="text-sm leading-relaxed text-foreground/90">
              {data.explanation}
            </p>
          )}

          <p className="border-t border-border/50 pt-3 font-mono text-[11px] tabular-nums text-muted">
            Model {data.model_version ?? "unknown"} · Trade date{" "}
            {data.trade_date}
          </p>
        </div>

        <div className="lg:border-l lg:border-border/50 lg:pl-6">
          <ShapWaterfall drivers={drivers} />
        </div>
      </div>
    </GlassCard>
  );
}
