import { ArrowDownRight, ArrowUpRight, Minus, Users } from "lucide-react";
import Link from "next/link";

import { GlassCard } from "@/components/motion/GlassCard";
import { apiFetch } from "@/lib/api";
import { formatPct, formatPrice } from "@/lib/format";
import type { components } from "@/types/api";

type SimilarStocksResponse = components["schemas"]["SimilarStocksResponse"];

interface SimilarCompaniesProps {
  symbol: string;
  /** Optional pre-fetched payload from the parent page's parallel Promise.all. */
  data?: SimilarStocksResponse | null;
  failed?: boolean;
}

function signalBadgeClasses(signal: string): string {
  const upper = signal.trim().toUpperCase();
  if (upper === "BUY") {
    return "border-positive/30 bg-positive/10 text-positive";
  }
  if (upper === "SELL") {
    return "border-negative/30 bg-negative/10 text-negative";
  }
  return "border-accent/35 bg-accent/10 text-accent";
}

function dayChangeMeta(pct: number | null | undefined): {
  classes: string;
  icon: React.ReactNode;
} {
  if (pct === null || pct === undefined || !Number.isFinite(pct) || Math.abs(pct) < 0.005) {
    return {
      classes: "border-border/70 bg-foreground/[0.04] text-muted",
      icon: <Minus className="h-3 w-3" aria-hidden="true" />,
    };
  }
  if (pct > 0) {
    return {
      classes: "border-positive/30 bg-positive/10 text-positive",
      icon: <ArrowUpRight className="h-3 w-3" aria-hidden="true" />,
    };
  }
  return {
    classes: "border-negative/30 bg-negative/10 text-negative",
    icon: <ArrowDownRight className="h-3 w-3" aria-hidden="true" />,
  };
}

export async function SimilarCompanies({
  symbol,
  data,
  failed = false,
}: SimilarCompaniesProps) {
  let payload: SimilarStocksResponse | null = data ?? null;
  let loadFailed = failed;

  if (data === undefined && !failed) {
    try {
      payload = await apiFetch<SimilarStocksResponse>(
        `/stocks/${encodeURIComponent(symbol)}/similar?limit=5`,
        { revalidate: 3600 }
      );
    } catch {
      payload = null;
      loadFailed = true;
    }
  }

  const peers = payload?.similar ?? [];

  return (
    <GlassCard className="p-6">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Users className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            Similar Companies
          </h2>
        </div>
        {!loadFailed && peers.length > 0 && (
          <span className="font-mono text-[11px] tabular-nums text-muted">
            1Y return correlation
          </span>
        )}
      </div>

      {loadFailed ? (
        <p className="mt-4 text-sm text-muted">
          Similar company data is temporarily unavailable.
        </p>
      ) : peers.length === 0 ? (
        <p className="mt-4 text-sm text-muted">
          No correlated NIFTY 50 peers available for {symbol}.
        </p>
      ) : (
        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {peers.map((peer) => {
            const corr = Number.isFinite(peer.correlation)
              ? peer.correlation
              : 0;
            const corrRatio = Math.max(0, Math.min(1, Math.abs(corr)));
            const corrBarColor = corr >= 0 ? "bg-positive" : "bg-negative";
            const change = dayChangeMeta(peer.day_change_pct);
            const signalLabel = peer.signal?.trim().toUpperCase() || null;

            return (
              <Link
                key={peer.symbol}
                href={`/stocks/${encodeURIComponent(peer.symbol)}`}
                className="group block rounded-2xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
              >
                <GlassCard
                  hoverLift
                  className="flex h-full flex-col justify-between gap-3 p-4 transition-colors group-hover:border-accent/40"
                >
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-sm font-semibold tracking-tight text-foreground group-hover:text-accent">
                        {peer.symbol}
                      </span>
                      {signalLabel && (
                        <span
                          className={`rounded-full border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${signalBadgeClasses(
                            signalLabel
                          )}`}
                        >
                          {signalLabel}
                        </span>
                      )}
                    </div>

                    {peer.sector && (
                      <span className="inline-flex max-w-full truncate rounded-full border border-border/70 bg-background/50 px-2 py-0.5 text-[10px] text-muted">
                        {peer.sector}
                      </span>
                    )}
                  </div>

                  <div className="space-y-2.5">
                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-muted">Corr.</span>
                        <span className="font-mono tabular-nums text-foreground/90">
                          {corr.toFixed(2)}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-foreground/[0.08]">
                        <div
                          className={`h-full w-full origin-left rounded-full ${corrBarColor}`}
                          style={{ transform: `scaleX(${corrRatio})` }}
                        />
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs tabular-nums text-muted">
                        ₹{formatPrice(peer.close)}
                      </span>
                      <span
                        className={`inline-flex items-center gap-0.5 rounded-full border px-1.5 py-0.5 font-mono text-[10px] font-medium tabular-nums ${change.classes}`}
                      >
                        {change.icon}
                        {formatPct(peer.day_change_pct)}
                      </span>
                    </div>
                  </div>
                </GlassCard>
              </Link>
            );
          })}
        </div>
      )}
    </GlassCard>
  );
}
