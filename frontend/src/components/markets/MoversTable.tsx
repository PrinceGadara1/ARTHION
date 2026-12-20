"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import Link from "next/link";

import { GlassCard } from "@/components/motion/GlassCard";
import { Stagger, StaggerItem } from "@/components/motion/Stagger";
import { formatPct, formatPrice } from "@/lib/format";
import type { components } from "@/types/api";

type MarketMover = components["schemas"]["MarketMover"];

interface MoversTableProps {
  gainers: MarketMover[];
  losers: MarketMover[];
}

function MoverCard({
  title,
  id,
  rows,
  emptyText,
  tone,
}: {
  title: string;
  id: string;
  rows: MarketMover[];
  emptyText: string;
  tone: "positive" | "negative";
}) {
  const HeadingIcon = tone === "positive" ? ArrowUpRight : ArrowDownRight;
  const headingTone = tone === "positive" ? "text-positive" : "text-negative";

  return (
    <article aria-labelledby={id}>
      <GlassCard className="h-full overflow-hidden">
        <div className="flex items-center gap-2 border-b border-border/70 px-5 py-3.5">
          <HeadingIcon
            className={`h-4 w-4 shrink-0 ${headingTone}`}
            aria-hidden="true"
          />
          <h2
            id={id}
            className="text-sm font-semibold tracking-tight text-foreground"
          >
            {title}
          </h2>
        </div>

        {rows.length === 0 ? (
          <p className="px-5 py-6 text-sm text-muted">{emptyText}</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-border/70 text-[11px] font-medium uppercase tracking-wider text-muted">
                  <th scope="col" className="px-5 py-2.5">
                    Symbol
                  </th>
                  <th scope="col" className="px-3 py-2.5 text-right">
                    Close
                  </th>
                  <th scope="col" className="px-5 py-2.5 text-right">
                    Change
                  </th>
                </tr>
              </thead>
              <Stagger
                as="tbody"
                inView
                staggerChildren={0.05}
                className="divide-y divide-border/60"
              >
                {rows.map((row) => {
                  const isUp = row.day_change_pct > 0;
                  const isDown = row.day_change_pct < 0;
                  const chipClass = isUp
                    ? "border-positive/35 bg-positive/[0.06] text-positive dark:bg-positive/10"
                    : isDown
                      ? "border-negative/35 bg-negative/[0.06] text-negative dark:bg-negative/10"
                      : "border-border/80 bg-background/50 text-muted";
                  const sweepVia = isUp
                    ? "after:via-positive/[0.12]"
                    : isDown
                      ? "after:via-negative/[0.12]"
                      : "after:via-accent/[0.12]";
                  const Icon = isUp
                    ? ArrowUpRight
                    : isDown
                      ? ArrowDownRight
                      : Minus;
                  const directionLabel = isUp
                    ? "up"
                    : isDown
                      ? "down"
                      : "unchanged";

                  return (
                    <StaggerItem
                      key={row.symbol}
                      as="tr"
                      className={`group relative [clip-path:inset(0)] after:pointer-events-none after:absolute after:inset-0 after:-translate-x-full after:bg-gradient-to-r after:from-transparent ${sweepVia} after:to-transparent after:content-[''] after:transition-none hover:after:translate-x-full motion-safe:hover:after:transition-transform motion-safe:hover:after:duration-500 motion-safe:hover:after:ease-out motion-reduce:after:hidden`}
                    >
                      <td className="px-5 py-3">
                        <Link
                          href={`/stocks/${encodeURIComponent(row.symbol)}`}
                          className="rounded-sm font-mono font-semibold text-foreground transition-colors hover:text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
                        >
                          {row.symbol}
                        </Link>
                        {row.sector && (
                          <p className="mt-0.5 text-xs text-muted">
                            {row.sector}
                          </p>
                        )}
                      </td>
                      <td className="px-3 py-3 text-right font-mono tabular-nums text-foreground">
                        {formatPrice(row.close)}
                      </td>
                      <td className="px-5 py-3 text-right">
                        <span
                          className={`inline-flex items-center justify-end gap-1 rounded-full border px-2 py-0.5 font-mono text-xs font-medium tabular-nums ${chipClass}`}
                        >
                          <Icon
                            className="h-3.5 w-3.5 shrink-0"
                            aria-hidden="true"
                          />
                          <span className="sr-only">{directionLabel}</span>
                          <span>{formatPct(row.day_change_pct)}</span>
                        </span>
                      </td>
                    </StaggerItem>
                  );
                })}
              </Stagger>
            </table>
          </div>
        )}
      </GlassCard>
    </article>
  );
}

export function MoversTable({ gainers, losers }: MoversTableProps) {
  return (
    <section aria-label="Top market movers" className="grid gap-4 lg:grid-cols-2">
      <MoverCard
        id="top-gainers-heading"
        title="Top 5 Gainers"
        rows={gainers}
        emptyText="No gainer data available."
        tone="positive"
      />
      <MoverCard
        id="top-losers-heading"
        title="Top 5 Losers"
        rows={losers}
        emptyText="No loser data available."
        tone="negative"
      />
    </section>
  );
}
