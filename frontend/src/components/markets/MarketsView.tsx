"use client";

import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, ArrowUpRight, RefreshCw } from "lucide-react";
import Link from "next/link";

import { BreadthBar } from "@/components/markets/BreadthBar";
import { IndexCards } from "@/components/markets/IndexCards";
import { LivePriceProvider } from "@/components/markets/LivePriceProvider";
import { MoodSetter } from "@/components/markets/MoodSetter";
import { MoversTable } from "@/components/markets/MoversTable";
import { SectorHeatmap } from "@/components/markets/SectorHeatmap";
import { GlassCard } from "@/components/motion/GlassCard";
import { Stagger, StaggerItem } from "@/components/motion/Stagger";
import type { components } from "@/types/api";

type MarketOverviewResponse = components["schemas"]["MarketOverviewResponse"];

async function fetchOverview(): Promise<MarketOverviewResponse> {
  const response = await fetch("/api/market/overview", {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(`Market overview refresh failed (${response.status})`);
  }
  return (await response.json()) as MarketOverviewResponse;
}

function formatIstDate(raw?: string | null): string | null {
  if (!raw) {
    return null;
  }
  const parsed = new Date(raw.includes("T") ? raw : `${raw}T00:00:00+05:30`);
  if (Number.isNaN(parsed.getTime())) {
    return raw;
  }
  return new Intl.DateTimeFormat("en-IN", {
    weekday: "short",
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "Asia/Kolkata",
  }).format(parsed);
}

const IST_ISO_DATE_FMT = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

function toIstIsoDate(raw?: string | null): string | null {
  if (!raw) {
    return null;
  }
  const parsed = new Date(raw.includes("T") ? raw : `${raw}T00:00:00+05:30`);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  return IST_ISO_DATE_FMT.format(parsed);
}

interface MarketsViewProps {
  initialData: MarketOverviewResponse;
  loggedIn?: boolean;
  todayIst?: string;
}

export function MarketsView({
  initialData,
  loggedIn = false,
  todayIst,
}: MarketsViewProps) {
  const { data, isFetching, isError } = useQuery<MarketOverviewResponse>({
    queryKey: ["overview"],
    queryFn: fetchOverview,
    initialData,
    refetchInterval: 60_000,
    refetchIntervalInBackground: false,
  });

  const istDate = formatIstDate(data.as_of);
  const asOfIso = toIstIsoDate(data.as_of);
  const referenceTodayIst = todayIst ?? IST_ISO_DATE_FMT.format(new Date());
  const isTodayIst = asOfIso !== null && asOfIso === referenceTodayIst;

  return (
    <Stagger className="mx-auto max-w-6xl space-y-6">
      <StaggerItem>
        <header className="space-y-5 border-b border-border/60 pb-6">
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
            <p className="flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] uppercase tracking-[0.18em] text-accent">
              <span className="inline-flex items-center gap-2">
                <span
                  aria-hidden="true"
                  className="h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_8px_rgb(var(--accent)/0.8)]"
                />
                <span>ARTHION</span>
              </span>
              <span aria-hidden="true" className="hidden text-border sm:inline">
                /
              </span>
              <span className="basis-full whitespace-nowrap text-muted sm:basis-auto">
                Beyond Data. Into Intelligence.
              </span>
            </p>
            <div className="flex items-center gap-3 font-mono text-xs tabular-nums text-muted">
              {isFetching && (
                <span className="inline-flex items-center gap-1.5" aria-live="polite">
                  <RefreshCw
                    className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none"
                    aria-hidden="true"
                  />
                  Refreshing
                </span>
              )}
              {(istDate || data.as_of) && (
                <span>
                  {isTodayIst ? "Live session · " : "Latest close · "}
                  {istDate ?? data.as_of} · IST
                </span>
              )}
            </div>
          </div>

          <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
            <div className="max-w-2xl space-y-2.5">
              <h1 className="font-display text-4xl leading-[1.03] tracking-tight text-foreground sm:text-5xl lg:text-[3.5rem]">
                {isTodayIst ? (
                  <>
                    Today in the{" "}
                    <span className="italic text-accent">market</span>
                  </>
                ) : (
                  <>
                    Market <span className="italic text-accent">Intelligence</span>
                  </>
                )}
              </h1>
              <p className="font-sans text-sm leading-relaxed text-muted sm:text-[15px]">
                AI-powered equity research, quantitative analytics and predictive
                market intelligence.
              </p>
            </div>

            <nav
              aria-label="Research workspaces"
              className="flex flex-wrap items-center gap-2"
            >
              <Link
                href="/screener"
                className="inline-flex items-center gap-1.5 rounded-full border border-border/80 bg-card/65 px-3.5 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-accent/50 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                <span>Equity Screener</span>
                <ArrowUpRight className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
              </Link>
              <Link
                href="/nifty"
                className="inline-flex items-center gap-1.5 rounded-full border border-border/80 bg-card/65 px-3.5 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-accent/50 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                <span>NIFTY Forecast</span>
                <ArrowUpRight className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
              </Link>
              <Link
                href="/watchlist"
                className="inline-flex items-center gap-1.5 rounded-full border border-border/80 bg-card/65 px-3.5 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-accent/50 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                <span>Watchlist</span>
                <ArrowUpRight className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
              </Link>
            </nav>
          </div>
        </header>
      </StaggerItem>

      {data.is_stale && (
        <StaggerItem>
          <div
            role="status"
            className="flex items-start gap-2.5 rounded-2xl border border-accent/40 bg-accent/[0.08] px-4 py-3 text-sm text-foreground backdrop-blur-md"
          >
            <AlertTriangle
              className="mt-0.5 h-4 w-4 shrink-0 text-accent"
              aria-hidden="true"
            />
            <p>
              Market snapshot may be stale
              {data.as_of ? (
                <>
                  {" "}
                  (last trade date{" "}
                  <span className="font-mono tabular-nums">{data.as_of}</span>)
                </>
              ) : (
                ""
              )}
              . Values reflect the latest available close in storage.
            </p>
          </div>
        </StaggerItem>
      )}

      {isError && (
        <StaggerItem>
          <GlassCard role="status" className="px-4 py-2.5 text-xs text-muted">
            Could not refresh market data just now — showing the last loaded snapshot.
          </GlassCard>
        </StaggerItem>
      )}

      <StaggerItem>
        <LivePriceProvider loggedIn={loggedIn}>
          <MoodSetter indices={data.indices} />
          <IndexCards
            indices={data.indices}
            asOf={data.as_of}
            loggedIn={loggedIn}
          />
        </LivePriceProvider>
      </StaggerItem>

      <StaggerItem>
        <BreadthBar breadth={data.breadth} />
      </StaggerItem>

      <StaggerItem>
        <SectorHeatmap sectors={data.sectors} />
      </StaggerItem>

      <StaggerItem>
        <MoversTable gainers={data.gainers} losers={data.losers} />
      </StaggerItem>

      <StaggerItem>
        <footer className="border-t border-border/60 pt-4 text-xs text-muted">
          {data.disclaimer}
        </footer>
      </StaggerItem>
    </Stagger>
  );
}
