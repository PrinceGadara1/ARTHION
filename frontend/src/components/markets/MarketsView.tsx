"use client";

import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, RefreshCw } from "lucide-react";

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
        <header className="flex flex-wrap items-end justify-between gap-4 pb-1">
          <div className="space-y-2">
            {istDate && isTodayIst && (
              <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent [font-variant-caps:all-small-caps]">
                {istDate} · IST
              </p>
            )}
            {!isTodayIst && (
              <p className="font-mono text-xs uppercase tracking-[0.16em] text-accent [font-variant-caps:all-small-caps]">
                Latest available close · IST
              </p>
            )}
            <h1 className="font-display text-4xl leading-[1.05] tracking-tight text-foreground sm:text-5xl lg:text-6xl">
              {isTodayIst ? (
                <>
                  Today in the <span className="italic text-accent">market</span>
                </>
              ) : (
                <>
                  Latest <span className="italic text-accent">session</span>
                  {istDate ? (
                    <span className="mt-1 block font-mono text-base font-medium tracking-normal text-muted sm:text-lg">
                      {istDate}
                    </span>
                  ) : null}
                </>
              )}
            </h1>
            <p className="max-w-2xl font-sans text-sm text-muted sm:text-base">
              NIFTY 50 breadth, benchmark indices, sector performance, and daily movers.
            </p>
          </div>
          <div className="flex items-center gap-2 font-mono text-xs tabular-nums text-muted">
            {isFetching && (
              <span className="inline-flex items-center gap-1.5" aria-live="polite">
                <RefreshCw
                  className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none"
                  aria-hidden="true"
                />
                Refreshing
              </span>
            )}
            {data.as_of && <span>Data as of {data.as_of}</span>}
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
