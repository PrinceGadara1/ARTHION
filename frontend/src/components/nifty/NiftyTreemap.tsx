"use client";

import { m, useReducedMotion } from "motion/react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { GlassCard } from "@/components/motion";
import { formatCrore, formatPct, formatPrice } from "@/lib/format";
import { heatColor } from "@/lib/heat-color";
import {
  buildTreemap,
  type ScreenerUniverseItem,
  type TreemapTile,
} from "@/lib/treemap";

interface NiftyTreemapProps {
  stocks: ScreenerUniverseItem[] | null;
}

const DEFAULT_WIDTH = 960;
const TREEMAP_HEIGHT = 500;
const EASE = [0.22, 1, 0.36, 1] as const;

export function NiftyTreemap({ stocks }: NiftyTreemapProps) {
  const prefersReduced = useReducedMotion();
  const containerRef = useRef<HTMLDivElement>(null);
  const [containerWidth, setContainerWidth] = useState<number>(DEFAULT_WIDTH);
  const [hovered, setHovered] = useState<{
    tile: TreemapTile;
    x: number;
    y: number;
  } | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const update = () => {
      const nextWidth = Math.floor(el.getBoundingClientRect().width);
      if (nextWidth > 0) {
        setContainerWidth((prev) => (prev === nextWidth ? prev : nextWidth));
      }
    };
    update();

    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const layout = useMemo(() => {
    if (!stocks || stocks.length === 0) {
      return { sectors: [], tiles: [], usedEqualFallback: false };
    }
    return buildTreemap(stocks, containerWidth, TREEMAP_HEIGHT);
  }, [stocks, containerWidth]);

  const sortedForMobile = useMemo(() => {
    if (!stocks) return [];
    return [...stocks].sort((a, b) => {
      const ac = typeof a.market_cap === "number" && Number.isFinite(a.market_cap) ? a.market_cap : null;
      const bc = typeof b.market_cap === "number" && Number.isFinite(b.market_cap) ? b.market_cap : null;
      if (ac === null && bc === null) return a.symbol.localeCompare(b.symbol);
      if (ac === null) return 1;
      if (bc === null) return -1;
      return bc - ac;
    });
  }, [stocks]);

  const legendGradient = `linear-gradient(90deg, ${heatColor(-3)}, ${heatColor(-1.5)}, ${heatColor(0)}, ${heatColor(1.5)}, ${heatColor(3)})`;

  return (
    <section aria-labelledby="nifty-treemap-heading" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="nifty-treemap-heading"
            className="font-display text-2xl tracking-tight text-foreground"
          >
            NIFTY 50 Map
          </h2>
          <p className="text-xs text-muted">
            Tile area is proportional to market cap; colour tracks 1-day return.
            {layout.usedEqualFallback
              ? " Market cap data missing — using equal-area tiles."
              : ""}
          </p>
        </div>

        <div
          aria-label="Heatmap colour scale from -3% to +3%"
          className="flex items-center gap-2 font-mono text-[11px] tabular-nums text-muted"
        >
          <span>-3%</span>
          <span
            aria-hidden="true"
            className="h-2.5 w-24 rounded-full border border-border/80 sm:w-28"
            style={{ background: legendGradient }}
          />
          <span>+3%</span>
        </div>
      </div>

      {!stocks || stocks.length === 0 ? (
        <GlassCard className="p-6 text-sm text-muted">
          Heatmap data unavailable
        </GlassCard>
      ) : (
        <GlassCard className="overflow-hidden p-3 sm:p-4">
          {/* Desktop / tablet squarified treemap */}
          <div
            ref={containerRef}
            className="relative hidden w-full sm:block"
            style={{ height: `${TREEMAP_HEIGHT}px` }}
            onMouseLeave={() => setHovered(null)}
          >
            {/* Sector group boxes & labels */}
            {layout.sectors.map((sector) => (
              <div
                key={sector.sector}
                aria-hidden="true"
                className="pointer-events-none absolute overflow-hidden rounded-lg border border-border/60 bg-background/35"
                style={{
                  left: `${sector.x}px`,
                  top: `${sector.y}px`,
                  width: `${sector.width}px`,
                  height: `${sector.height}px`,
                }}
              >
                {sector.width >= 56 && sector.height >= 28 ? (
                  <div className="truncate px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-muted">
                    {sector.sector}
                  </div>
                ) : null}
              </div>
            ))}

            {/* Leaf stock tiles */}
            {layout.tiles.map((tile, idx) => {
              const showSymbol = tile.width >= 48 && tile.height >= 28;
              const showPct = tile.width >= 56 && tile.height >= 44;
              const pctText = formatPct(tile.dayChangePct);
              const bg = heatColor(tile.dayChangePct ?? 0);
              const tileLabel = `${tile.symbol} (${tile.sector}): ${pctText}, price ${formatPrice(tile.close)}, market cap ${formatCrore(tile.marketCap)}`;

              const handleEnter = () => {
                setHovered({
                  tile,
                  x: tile.x + tile.width / 2,
                  y: tile.y,
                });
              };

              const linkInner = (
                <Link
                  href={`/stocks/${encodeURIComponent(tile.symbol)}`}
                  aria-label={tileLabel}
                  onMouseEnter={handleEnter}
                  onFocus={handleEnter}
                  onBlur={() => setHovered(null)}
                  style={{ backgroundColor: bg }}
                  className="flex h-full w-full flex-col items-center justify-center overflow-hidden rounded-md border border-background/50 px-1 text-center text-foreground transition-transform duration-150 ease-out hover:z-20 hover:scale-[1.03] hover:border-foreground/50 hover:shadow-lg focus-visible:z-20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  {showSymbol ? (
                    <span className="max-w-full truncate font-mono text-[11px] font-semibold leading-tight tracking-tight">
                      {tile.symbol}
                    </span>
                  ) : null}
                  {showPct ? (
                    <span className="mt-0.5 font-mono text-[10px] font-medium tabular-nums text-foreground/85">
                      {pctText}
                    </span>
                  ) : null}
                </Link>
              );

              if (prefersReduced) {
                return (
                  <div
                    key={tile.symbol}
                    className="absolute hover:z-20"
                    style={{
                      left: `${tile.x}px`,
                      top: `${tile.y}px`,
                      width: `${tile.width}px`,
                      height: `${tile.height}px`,
                    }}
                  >
                    {linkInner}
                  </div>
                );
              }

              return (
                <m.div
                  key={tile.symbol}
                  initial={{ opacity: 0, scale: 0.94 }}
                  whileInView={{ opacity: 1, scale: 1 }}
                  viewport={{ once: true, amount: 0.05 }}
                  transition={{
                    duration: 0.3,
                    delay: Math.min(idx * 0.012, 0.36),
                    ease: EASE,
                  }}
                  className="absolute hover:z-20"
                  style={{
                    left: `${tile.x}px`,
                    top: `${tile.y}px`,
                    width: `${tile.width}px`,
                    height: `${tile.height}px`,
                  }}
                >
                  {linkInner}
                </m.div>
              );
            })}

            {/* Interactive tooltip */}
            {hovered ? (
              <div
                role="tooltip"
                className="pointer-events-none absolute z-30 w-44 -translate-x-1/2 rounded-lg border border-border bg-card/95 px-3 py-2 text-[11px] shadow-xl backdrop-blur-md"
                style={{
                  left: `${Math.max(92, Math.min(containerWidth - 92, hovered.x))}px`,
                  top: `${Math.max(8, hovered.y > 90 ? hovered.y - 78 : hovered.y + hovered.tile.height + 8)}px`,
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-foreground">
                    {hovered.tile.symbol}
                  </span>
                  <span
                    className={`font-mono font-semibold tabular-nums ${
                      (hovered.tile.dayChangePct ?? 0) > 0
                        ? "text-positive"
                        : (hovered.tile.dayChangePct ?? 0) < 0
                          ? "text-negative"
                          : "text-muted"
                    }`}
                  >
                    {formatPct(hovered.tile.dayChangePct)}
                  </span>
                </div>
                <div className="truncate text-[10px] text-muted">
                  {hovered.tile.sector}
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[10px] tabular-nums text-foreground/90">
                  <span>₹{formatPrice(hovered.tile.close)}</span>
                  <span>{formatCrore(hovered.tile.marketCap)}</span>
                </div>
              </div>
            ) : null}
          </div>

          {/* Mobile (< sm): sorted list instead of cramped tiles */}
          <ul className="divide-y divide-border/50 sm:hidden">
            {sortedForMobile.map((item) => {
              const pct = item.day_change_pct;
              const colorClass =
                pct === null || pct === undefined || !Number.isFinite(pct)
                  ? "text-muted"
                  : pct > 0
                    ? "text-positive"
                    : pct < 0
                      ? "text-negative"
                      : "text-muted";
              return (
                <li key={item.symbol}>
                  <Link
                    href={`/stocks/${encodeURIComponent(item.symbol)}`}
                    className="flex items-center justify-between gap-3 py-2.5 transition-colors hover:bg-foreground/[0.03]"
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span
                        aria-hidden="true"
                        className="h-7 w-2 shrink-0 rounded-full"
                        style={{ backgroundColor: heatColor(pct ?? 0) }}
                      />
                      <div className="min-w-0">
                        <div className="font-mono text-xs font-semibold text-foreground">
                          {item.symbol}
                        </div>
                        <div className="truncate text-[11px] text-muted">
                          {item.sector ?? "—"} · {formatCrore(item.market_cap)}
                        </div>
                      </div>
                    </div>
                    <div className="shrink-0 text-right">
                      <div className="font-mono text-xs font-medium tabular-nums text-foreground">
                        {formatPrice(item.close)}
                      </div>
                      <div className={`font-mono text-[11px] font-medium tabular-nums ${colorClass}`}>
                        {formatPct(pct)}
                      </div>
                    </div>
                  </Link>
                </li>
              );
            })}
          </ul>

          {/* Screen-reader accessible tabular equivalent */}
          <table className="sr-only">
            <caption>NIFTY 50 constituents by market cap and daily change</caption>
            <thead>
              <tr>
                <th scope="col">Symbol</th>
                <th scope="col">Sector</th>
                <th scope="col">Price</th>
                <th scope="col">Day %</th>
                <th scope="col">Market Cap</th>
              </tr>
            </thead>
            <tbody>
              {sortedForMobile.map((item) => (
                <tr key={item.symbol}>
                  <td>{item.symbol}</td>
                  <td>{item.sector ?? "—"}</td>
                  <td>{formatPrice(item.close)}</td>
                  <td>{formatPct(item.day_change_pct)}</td>
                  <td>{formatCrore(item.market_cap)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </GlassCard>
      )}
    </section>
  );
}
