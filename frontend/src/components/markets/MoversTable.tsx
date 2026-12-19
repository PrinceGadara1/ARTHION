import Link from "next/link";
import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";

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
}: {
  title: string;
  id: string;
  rows: MarketMover[];
  emptyText: string;
}) {
  return (
    <article
      aria-labelledby={id}
      className="rounded-xl border border-border bg-card shadow-sm"
    >
      <div className="border-b border-border px-5 py-3.5">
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
              <tr className="border-b border-border text-xs font-medium uppercase tracking-wide text-muted">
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
            <tbody className="divide-y divide-border">
              {rows.map((row) => {
                const isUp = row.day_change_pct > 0;
                const isDown = row.day_change_pct < 0;
                const toneClass = isUp
                  ? "text-positive"
                  : isDown
                    ? "text-negative"
                    : "text-muted";
                const Icon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;
                const directionLabel = isUp ? "up" : isDown ? "down" : "unchanged";

                return (
                  <tr
                    key={row.symbol}
                    className="transition-colors hover:bg-background/50"
                  >
                    <td className="px-5 py-3">
                      <Link
                        href={`/stocks/${encodeURIComponent(row.symbol)}`}
                        className="font-semibold text-foreground hover:text-accent hover:underline"
                      >
                        {row.symbol}
                      </Link>
                      {row.sector && (
                        <p className="text-xs text-muted">{row.sector}</p>
                      )}
                    </td>
                    <td className="px-3 py-3 text-right tabular-nums text-foreground">
                      {formatPrice(row.close)}
                    </td>
                    <td className="px-5 py-3 text-right tabular-nums">
                      <span
                        className={`inline-flex items-center justify-end gap-1 font-medium ${toneClass}`}
                      >
                        <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span className="sr-only">{directionLabel}</span>
                        <span>{formatPct(row.day_change_pct)}</span>
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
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
      />
      <MoverCard
        id="top-losers-heading"
        title="Top 5 Losers"
        rows={losers}
        emptyText="No loser data available."
      />
    </section>
  );
}
