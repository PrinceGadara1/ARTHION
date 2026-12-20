"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { m, useReducedMotion } from "motion/react";

import { GlassCard } from "@/components/motion/GlassCard";
import { formatPct } from "@/lib/format";
import { heatColor } from "@/lib/heat-color";
import type { components } from "@/types/api";

type SectorPerformance = components["schemas"]["SectorPerformance"];

interface SectorHeatmapProps {
  sectors: SectorPerformance[];
}

const EASE = [0.22, 1, 0.36, 1] as const;

const gridVariants = {
  hidden: {},
  visible: {
    transition: {
      staggerChildren: 0.045,
    },
  },
};

const tileVariants = {
  hidden: { opacity: 0, scale: 0.92 },
  visible: {
    opacity: 1,
    scale: 1,
    transition: { duration: 0.35, ease: EASE },
  },
};

function weightingLabel(weighting: SectorPerformance["weighting"]): string {
  return weighting === "market_cap" ? "cap-weighted" : "equal-weighted";
}

export function SectorHeatmap({ sectors }: SectorHeatmapProps) {
  const prefersReduced = useReducedMotion();

  const legendGradient = `linear-gradient(90deg, ${heatColor(-3)}, ${heatColor(-1.5)}, ${heatColor(0)}, ${heatColor(1.5)}, ${heatColor(3)})`;

  return (
    <section aria-labelledby="sectors-heading">
      <GlassCard className="p-5">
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
            className="flex items-center gap-2 font-mono text-[11px] tabular-nums text-muted"
          >
            <span>-3%</span>
            <span
              aria-hidden="true"
              className="h-2.5 w-28 rounded-full border border-border/80 sm:w-32"
              style={{ background: legendGradient }}
            />
            <span>+3%</span>
          </div>
        </div>

        {sectors.length === 0 ? (
          <p className="mt-4 text-sm text-muted">
            No sector performance data available.
          </p>
        ) : prefersReduced ? (
          <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4">
            {sectors.map((sector) => (
              <SectorTile key={sector.sector} sector={sector} />
            ))}
          </div>
        ) : (
          <m.div
            className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4"
            variants={gridVariants}
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, amount: 0.1 }}
          >
            {sectors.map((sector) => (
              <m.div key={sector.sector} variants={tileVariants}>
                <SectorTile sector={sector} />
              </m.div>
            ))}
          </m.div>
        )}
      </GlassCard>
    </section>
  );
}

function SectorTile({ sector }: { sector: SectorPerformance }) {
  const isUp = sector.change_pct > 0;
  const isDown = sector.change_pct < 0;
  const Icon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;
  const directionLabel = isUp ? "up" : isDown ? "down" : "unchanged";
  const pctText = formatPct(sector.change_pct);
  const wLabel = weightingLabel(sector.weighting);
  const detail = `${sector.sector}: ${pctText} (${sector.advancers} advancers, ${sector.decliners} decliners, ${sector.count} stocks, ${wLabel})`;

  const glowShadow = isUp
    ? "after:shadow-[0_10px_28px_-6px_rgb(var(--positive)/0.45)]"
    : isDown
      ? "after:shadow-[0_10px_28px_-6px_rgb(var(--negative)/0.45)]"
      : "after:shadow-[0_10px_28px_-6px_rgb(var(--accent)/0.35)]";

  return (
    <div
      tabIndex={0}
      title={detail}
      aria-label={detail}
      className={`group relative flex min-h-[5rem] cursor-default flex-col justify-between rounded-xl border border-border/80 p-3.5 text-foreground after:pointer-events-none after:absolute after:inset-0 after:rounded-[inherit] after:opacity-0 after:content-[''] motion-safe:transition-transform motion-safe:duration-200 motion-safe:ease-out motion-safe:after:transition-opacity motion-safe:after:duration-200 motion-safe:hover:-translate-y-0.5 motion-safe:focus-visible:-translate-y-0.5 hover:after:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background focus-visible:after:opacity-100 ${glowShadow}`}
      style={{ backgroundColor: heatColor(sector.change_pct) }}
    >
      <span className="relative z-[1] text-xs font-medium leading-tight text-foreground">
        {sector.sector}
      </span>
      <span className="relative z-[1] mt-2 inline-flex items-center gap-1 font-mono text-sm font-semibold tabular-nums text-foreground">
        <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span className="sr-only">{directionLabel}</span>
        <span>{pctText}</span>
      </span>
    </div>
  );
}
