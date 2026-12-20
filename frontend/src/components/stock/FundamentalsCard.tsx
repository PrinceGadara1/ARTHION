import { BarChart3, Info } from "lucide-react";

import { GlassCard } from "@/components/motion/GlassCard";
import { Week52Range } from "@/components/stock/Week52Range";
import { formatCrore, formatFraction, formatRatio } from "@/lib/format";
import type { components } from "@/types/api";

type FundamentalsSummary = components["schemas"]["FundamentalsSummary"];

interface FundamentalsCardProps {
  fundamentals: FundamentalsSummary | null | undefined;
  currentPrice?: number | null;
}

const IST_DATE_FMT = new Intl.DateTimeFormat("en-IN", {
  timeZone: "Asia/Kolkata",
  day: "numeric",
  month: "short",
  year: "numeric",
});

function formatUpdatedDate(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) return null;
  return IST_DATE_FMT.format(parsed);
}

function formatRoeFraction(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  const pct = value * 100;
  const rounded = Math.abs(pct) < 0.005 ? 0 : pct;
  return `${rounded.toFixed(2)}%`;
}

interface MetricRow {
  label: string;
  value: string;
  isMissing: boolean;
  hint: string;
  valueClass?: string;
}

export function FundamentalsCard({
  fundamentals,
  currentPrice,
}: FundamentalsCardProps) {
  const f = fundamentals;
  const updatedLabel = formatUpdatedDate(f?.updated_at);

  const peText = formatRatio(f?.pe_ratio);
  const pbText = formatRatio(f?.pb_ratio);
  const roeText = formatRoeFraction(f?.roe);
  const deText = formatRatio(f?.debt_equity);
  const revGrowthText = formatFraction(f?.revenue_growth);
  const mcapText = formatCrore(f?.market_cap);

  const revGrowthTone =
    f?.revenue_growth !== null &&
    f?.revenue_growth !== undefined &&
    Number.isFinite(f.revenue_growth)
      ? f.revenue_growth > 0
        ? "text-positive"
        : f.revenue_growth < 0
          ? "text-negative"
          : "text-foreground"
      : "text-muted";

  const rows: MetricRow[] = [
    {
      label: "P/E",
      value: peText,
      isMissing: peText === "N/A",
      hint: "Share price divided by trailing earnings per share; shows how much investors pay per rupee of profit.",
    },
    {
      label: "P/B",
      value: pbText,
      isMissing: pbText === "N/A",
      hint: "Share price divided by book value per share; compares market valuation against net assets.",
    },
    {
      label: "ROE",
      value: roeText,
      isMissing: roeText === "N/A",
      hint: "Return on equity: net income as a percentage of shareholders' equity over the trailing year.",
    },
    {
      label: "Debt/Equity",
      value: deText,
      isMissing: deText === "N/A",
      hint: "Total debt relative to shareholders' equity (reported as a percentage by the data source, e.g. 44.33 ≈ 0.44x).",
    },
    {
      label: "Revenue growth",
      value: revGrowthText,
      isMissing: revGrowthText === "N/A",
      hint: "Year-over-year percentage change in top-line revenue.",
      valueClass: revGrowthTone,
    },
    {
      label: "Market cap",
      value: mcapText,
      isMissing: mcapText === "N/A",
      hint: "Total equity value of all outstanding shares in Indian rupees.",
    },
  ];

  return (
    <GlassCard className="p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            Fundamentals
          </h2>
        </div>

        {updatedLabel && (
          <span className="font-mono text-[11px] tabular-nums text-muted">
            Data updated {updatedLabel}
          </span>
        )}
      </div>

      <dl className="mt-5 grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3">
        {rows.map((row) => (
          <div
            key={row.label}
            className="border-b border-border/45 pb-3 [&:nth-last-child(-n+2)]:border-b-0 sm:[&:nth-last-child(-n+2)]:border-b-0 sm:[&:nth-last-child(-n+3)]:border-b-0"
          >
            <dt className="flex items-center gap-1 text-xs text-muted">
              <span>{row.label}</span>
              <span className="group relative inline-flex">
                <button
                  type="button"
                  aria-label={`About ${row.label}: ${row.hint}`}
                  className="inline-flex h-4 w-4 items-center justify-center rounded-full text-muted/75 transition-colors hover:text-accent focus-visible:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  <Info className="h-3 w-3" aria-hidden="true" />
                </button>
                <span
                  role="tooltip"
                  className="pointer-events-none invisible absolute bottom-full left-0 z-20 mb-2 w-52 max-w-[calc(100vw-3rem)] rounded-lg border border-border bg-card px-2.5 py-2 text-[11px] leading-snug text-foreground shadow-lg opacity-0 transition-opacity duration-150 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100"
                >
                  {row.hint}
                </span>
              </span>
            </dt>
            <dd
              title={
                row.isMissing ? "Not reported by the data source" : undefined
              }
              className={`mt-1 font-mono text-base font-semibold tabular-nums ${
                row.isMissing
                  ? "text-muted"
                  : (row.valueClass ?? "text-foreground")
              }`}
            >
              {row.value}
              {row.isMissing && (
                <span className="sr-only">
                  {" "}
                  (Not reported by the data source)
                </span>
              )}
            </dd>
          </div>
        ))}
      </dl>

      <div className="mt-4">
        <Week52Range
          low={f?.week52_low}
          high={f?.week52_high}
          position={f?.week52_position}
          currentPrice={currentPrice}
        />
      </div>
    </GlassCard>
  );
}
