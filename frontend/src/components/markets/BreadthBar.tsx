import type { components } from "@/types/api";

type MarketBreadth = components["schemas"]["MarketBreadth"];

interface BreadthBarProps {
  breadth: MarketBreadth;
}

export function BreadthBar({ breadth }: BreadthBarProps) {
  const { advancers, decliners, unchanged } = breadth;
  const total = advancers + decliners + unchanged;
  const advPct = total > 0 ? (advancers / total) * 100 : 0;
  const unchPct = total > 0 ? (unchanged / total) * 100 : 0;
  const decPct = total > 0 ? (decliners / total) * 100 : 0;

  return (
    <section
      aria-labelledby="breadth-heading"
      className="rounded-xl border border-border bg-card p-5 shadow-sm"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2
          id="breadth-heading"
          className="text-sm font-semibold tracking-tight text-foreground"
        >
          Market Breadth
        </h2>
        <p className="text-xs text-muted tabular-nums">
          {total} {total === 1 ? "stock" : "stocks"} tracked
        </p>
      </div>

      <div
        role="img"
        aria-label={`Advancers ${advancers}, unchanged ${unchanged}, decliners ${decliners} out of ${total} stocks`}
        className="mt-3 flex h-3 w-full overflow-hidden rounded-full bg-border"
      >
        {advancers > 0 && (
          <div
            className="h-full bg-positive transition-[width] duration-300"
            style={{ width: `${advPct}%` }}
          />
        )}
        {unchanged > 0 && (
          <div
            className="h-full bg-muted/40 transition-[width] duration-300"
            style={{ width: `${unchPct}%` }}
          />
        )}
        {decliners > 0 && (
          <div
            className="h-full bg-negative transition-[width] duration-300"
            style={{ width: `${decPct}%` }}
          />
        )}
      </div>

      <dl className="mt-3 grid grid-cols-3 gap-3 text-sm">
        <div>
          <dt className="flex items-center gap-1.5 text-xs text-muted">
            <span className="h-2 w-2 rounded-full bg-positive" aria-hidden="true" />
            Advancers
          </dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-positive">
            {advancers}
          </dd>
        </div>
        <div className="text-center">
          <dt className="flex items-center justify-center gap-1.5 text-xs text-muted">
            <span className="h-2 w-2 rounded-full bg-muted/50" aria-hidden="true" />
            Unchanged
          </dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-foreground">
            {unchanged}
          </dd>
        </div>
        <div className="text-right">
          <dt className="flex items-center justify-end gap-1.5 text-xs text-muted">
            <span className="h-2 w-2 rounded-full bg-negative" aria-hidden="true" />
            Decliners
          </dt>
          <dd className="mt-0.5 font-semibold tabular-nums text-negative">
            {decliners}
          </dd>
        </div>
      </dl>
    </section>
  );
}
