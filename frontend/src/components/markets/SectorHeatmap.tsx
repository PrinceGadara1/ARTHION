import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";

import { formatPct } from "@/lib/format";
import { heatColor } from "@/lib/heat-color";
import type { components } from "@/types/api";

type SectorPerformance = components["schemas"]["SectorPerformance"];

interface SectorHeatmapProps {
  sectors: SectorPerformance[];
}

function weightingLabel(weighting: SectorPerformance["weighting"]): string {
  return weighting === "market_cap" ? "cap-weighted" : "equal-weighted";
}

export function SectorHeatmap({ sectors }: SectorHeatmapProps) {
  return (
    <section
      aria-labelledby="sectors-heading"
      className="rounded-xl border border-border bg-card p-5 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="sectors-heading"
            className="text-sm font-semibold tracking-tight text-foreground"
          >
            Sector Heatmap
          </h2>
          <p className="mt-0.5 text-xs text-muted">
            Hover or focus a tile for advance/decline counts and weighting method.
          </p>
        </div>

        <div
          aria-label="Heatmap colour scale from -3% to +3%"
          className="flex items-center gap-1.5 text-[11px] text-muted tabular-nums"
        >
          <span>-3%</span>
          <div className="flex items-center gap-0.5" aria-hidden="true">
            {[-3, -1.5, 0, 1.5, 3].map((step) => (
              <span
                key={step}
                className="h-3 w-5 rounded-sm border border-border"
                style={{ backgroundColor: heatColor(step) }}
              />
            ))}
          </div>
          <span>+3%</span>
        </div>
      </div>

      {sectors.length === 0 ? (
        <p className="mt-4 text-sm text-muted">No sector performance data available.</p>
      ) : (
        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4">
          {sectors.map((sector) => {
            const isUp = sector.change_pct > 0;
            const isDown = sector.change_pct < 0;
            const Icon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;
            const pctText = formatPct(sector.change_pct);
            const wLabel = weightingLabel(sector.weighting);
            const detail = `${sector.sector}: ${pctText} (${sector.advancers} advancers, ${sector.decliners} decliners, ${sector.count} stocks, ${wLabel})`;

            return (
              <div
                key={sector.sector}
                tabIndex={0}
                title={detail}
                aria-label={detail}
                className="flex min-h-[4.75rem] flex-col justify-between rounded-lg border border-border p-3 text-foreground transition-transform focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                style={{ backgroundColor: heatColor(sector.change_pct) }}
              >
                <span className="text-xs font-medium leading-tight">
                  {sector.sector}
                </span>
                <span className="mt-2 inline-flex items-center gap-1 text-sm font-semibold tabular-nums">
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{pctText}</span>
                </span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
