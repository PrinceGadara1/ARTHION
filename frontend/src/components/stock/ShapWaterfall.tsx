"use client";

import { m, useReducedMotion } from "motion/react";
import { useMemo } from "react";

import { formatFeatureLabel } from "@/lib/feature-labels";
import {
  computeWaterfallLayout,
  type ShapDriver,
  type WaterfallBar,
} from "@/lib/shap";

interface ShapWaterfallProps {
  drivers: readonly ShapDriver[];
}

const SVG_WIDTH = 360;
const PAD_X = 8;
const PLOT_WIDTH = SVG_WIDTH - PAD_X * 2;
const AXIS_TOP = 24;
const ROW_HEIGHT = 50;
const BAR_OFFSET_Y = 22;
const BAR_HEIGHT = 15;
const TOTAL_BAR_HEIGHT = 17;
const TOTAL_GAP = 10;
const BOTTOM_PAD = 8;
const EASE = [0.22, 1, 0.36, 1] as const;

function formatSigned(val: number): string {
  const fixed = Math.abs(val) < 0.005 && val !== 0 ? val.toFixed(3) : val.toFixed(2);
  if (val > 0) return `+${fixed}`;
  if (val < 0) return `-${fixed.replace(/^-/, "")}`;
  return "0.00";
}

function formatRawValue(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs >= 1000) return val.toLocaleString("en-IN", { maximumFractionDigits: 1 });
  if (abs >= 1) return val.toFixed(2);
  return val.toFixed(3);
}

function formatSharePct(val: number | null): string {
  if (val === null || !Number.isFinite(val)) return "—";
  return `${val.toFixed(0)}%`;
}

function truncateLabel(label: string, maxLen = 22): string {
  return label.length > maxLen ? `${label.slice(0, maxLen - 1)}…` : label;
}

function barFill(sign: WaterfallBar["sign"]): string {
  if (sign === "positive") return "rgb(var(--positive))";
  if (sign === "negative") return "rgb(var(--negative))";
  return "rgb(var(--muted))";
}

export function ShapWaterfall({ drivers }: ShapWaterfallProps) {
  const prefersReduced = useReducedMotion();
  const layout = useMemo(
    () => computeWaterfallLayout(drivers, PLOT_WIDTH),
    [drivers]
  );

  if (layout.bars.length === 0) {
    return (
      <div className="rounded-xl border border-border/60 bg-background/40 p-4 text-sm text-muted">
        No feature driver breakdown is available for this signal.
      </div>
    );
  }

  const nonTotalCount = layout.bars.filter((b) => !b.isTotal).length;
  const rowTops = layout.bars.map((bar, i) => {
    const base = AXIS_TOP + i * ROW_HEIGHT;
    return bar.isTotal ? base + TOTAL_GAP : base;
  });
  const totalHeight =
    AXIS_TOP + layout.bars.length * ROW_HEIGHT + TOTAL_GAP + BOTTOM_PAD;
  const zeroLineX = PAD_X + layout.zeroX;

  const summaryParts = layout.bars.map((bar) => {
    const displayLabel = bar.isTotal
      ? bar.label
      : formatFeatureLabel(bar.feature ?? bar.label);
    return `${displayLabel}: ${formatSigned(bar.shap)}`;
  });
  const imgLabel = `SHAP waterfall chart of top feature contributions. ${summaryParts.join("; ")}.`;

  return (
    <figure className="space-y-2">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-xs font-medium uppercase tracking-wider text-muted">
          Top Signal Drivers (SHAP)
        </h3>
        <span className="font-mono text-[11px] tabular-nums text-muted">
          Net{" "}
          <span
            className={
              layout.totalShap > 0
                ? "text-positive"
                : layout.totalShap < 0
                  ? "text-negative"
                  : "text-foreground"
            }
          >
            {formatSigned(layout.totalShap)}
          </span>
        </span>
      </div>

      <svg
        role="img"
        aria-label={imgLabel}
        viewBox={`0 0 ${SVG_WIDTH} ${totalHeight}`}
        className="h-auto w-full overflow-visible"
      >
        {/* Axis ticks */}
        {layout.ticks.map((tick) => {
          const span = layout.domain[1] - layout.domain[0] || 1;
          const tickX = PAD_X + ((tick - layout.domain[0]) / span) * PLOT_WIDTH;
          const isZero = Math.abs(tick) < 1e-9;
          return (
            <g key={tick}>
              <line
                x1={tickX}
                x2={tickX}
                y1={AXIS_TOP - 4}
                y2={totalHeight - BOTTOM_PAD}
                stroke={
                  isZero
                    ? "rgb(var(--foreground) / 0.35)"
                    : "rgb(var(--border) / 0.45)"
                }
                strokeWidth={isZero ? 1.25 : 1}
                strokeDasharray={isZero ? "3 3" : undefined}
              />
              <text
                x={tickX}
                y={13}
                textAnchor={
                  tickX <= PAD_X + 12
                    ? "start"
                    : tickX >= SVG_WIDTH - PAD_X - 12
                      ? "end"
                      : "middle"
                }
                fill={
                  isZero ? "rgb(var(--foreground) / 0.8)" : "rgb(var(--muted))"
                }
                fontSize={9.5}
                className="font-mono tabular-nums"
              >
                {isZero ? "0" : formatSigned(tick)}
              </text>
            </g>
          );
        })}

        {/* Bars & inline metadata */}
        {layout.bars.map((bar, idx) => {
          const yTop = rowTops[idx];
          const barY = yTop + BAR_OFFSET_Y;
          const barH = bar.isTotal ? TOTAL_BAR_HEIGHT : BAR_HEIGHT;
          const displayLabel = bar.isTotal
            ? bar.label
            : formatFeatureLabel(bar.feature ?? bar.label);
          const shortLabel = bar.isTotal
            ? bar.label
            : truncateLabel(displayLabel, 22);
          const rawX = PAD_X + bar.x;
          const renderWidth =
            bar.width > 0 ? bar.width : bar.shap !== 0 ? 2 : 0;
          const renderX =
            bar.width === 0 && bar.sign === "negative"
              ? rawX - renderWidth
              : rawX;

          const metaText = bar.isTotal
            ? formatSigned(bar.shap)
            : `${formatRawValue(bar.value)} · ${formatSharePct(bar.share_pct)} · ${formatSigned(bar.shap)}`;

          const fill = barFill(bar.sign);
          const originX = bar.sign === "negative" ? "100% 50%" : "0% 50%";

          // Step connector from end of this bar to start of next driver bar
          const showConnector = !bar.isTotal && idx < nonTotalCount - 1;
          const connectorX =
            bar.sign === "negative" ? rawX : rawX + renderWidth;
          const nextBarY = rowTops[idx + 1] + BAR_OFFSET_Y;

          return (
            <g key={bar.id}>
              {bar.isTotal && (
                <line
                  x1={PAD_X}
                  x2={SVG_WIDTH - PAD_X}
                  y1={yTop - TOTAL_GAP / 2}
                  y2={yTop - TOTAL_GAP / 2}
                  stroke="rgb(var(--border) / 0.7)"
                  strokeWidth={1}
                />
              )}

              <text
                x={PAD_X}
                y={yTop + 13}
                fill={
                  bar.isTotal
                    ? "rgb(var(--foreground))"
                    : "rgb(var(--foreground) / 0.9)"
                }
                fontSize={11}
                fontWeight={bar.isTotal ? 600 : 500}
              >
                <title>{displayLabel}</title>
                {shortLabel}
              </text>

              <text
                x={SVG_WIDTH - PAD_X}
                y={yTop + 13}
                textAnchor="end"
                fill={bar.isTotal ? fill : "rgb(var(--muted))"}
                fontSize={10}
                fontWeight={bar.isTotal ? 600 : 400}
                className="font-mono tabular-nums"
              >
                {metaText}
              </text>

              {/* Background slot */}
              <rect
                x={PAD_X}
                y={barY}
                width={PLOT_WIDTH}
                height={barH}
                rx={4}
                fill="rgb(var(--foreground) / 0.045)"
              />

              {/* Zero baseline marker inside row for total bar clarity */}
              {bar.isTotal && (
                <line
                  x1={zeroLineX}
                  x2={zeroLineX}
                  y1={barY - 2}
                  y2={barY + barH + 2}
                  stroke="rgb(var(--foreground) / 0.45)"
                  strokeWidth={1.25}
                />
              )}

              {/* Waterfall bar */}
              {renderWidth > 0 &&
                (prefersReduced ? (
                  <rect
                    x={renderX}
                    y={barY}
                    width={renderWidth}
                    height={barH}
                    rx={3}
                    fill={fill}
                    fillOpacity={bar.isTotal ? 0.95 : 0.85}
                    stroke={bar.isTotal ? "rgb(var(--foreground) / 0.2)" : undefined}
                    strokeWidth={bar.isTotal ? 1 : undefined}
                  />
                ) : (
                  <m.rect
                    x={renderX}
                    y={barY}
                    width={renderWidth}
                    height={barH}
                    rx={3}
                    fill={fill}
                    fillOpacity={bar.isTotal ? 0.95 : 0.85}
                    stroke={bar.isTotal ? "rgb(var(--foreground) / 0.2)" : undefined}
                    strokeWidth={bar.isTotal ? 1 : undefined}
                    style={{
                      transformBox: "fill-box",
                      transformOrigin: originX,
                    }}
                    initial={{ scaleX: 0 }}
                    animate={{ scaleX: 1 }}
                    transition={{
                      duration: 0.42,
                      delay: 0.08 + idx * 0.11,
                      ease: EASE,
                    }}
                  />
                ))}

              {showConnector && (
                <line
                  x1={connectorX}
                  x2={connectorX}
                  y1={barY + barH}
                  y2={nextBarY}
                  stroke="rgb(var(--muted) / 0.45)"
                  strokeWidth={1}
                  strokeDasharray="2 2"
                />
              )}
            </g>
          );
        })}
      </svg>

      {/* Accessible data table mirroring the SVG chart */}
      <table className="sr-only">
        <caption>SHAP feature contribution waterfall</caption>
        <thead>
          <tr>
            <th scope="col">Feature</th>
            <th scope="col">Value</th>
            <th scope="col">Share %</th>
            <th scope="col">SHAP Contribution</th>
            <th scope="col">Direction</th>
          </tr>
        </thead>
        <tbody>
          {layout.bars.map((bar) => (
            <tr key={bar.id}>
              <td>
                {bar.isTotal
                  ? bar.label
                  : formatFeatureLabel(bar.feature ?? bar.label)}
              </td>
              <td>{bar.isTotal ? "—" : formatRawValue(bar.value)}</td>
              <td>{bar.isTotal ? "—" : formatSharePct(bar.share_pct)}</td>
              <td>{formatSigned(bar.shap)}</td>
              <td>{bar.sign}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <figcaption className="text-[11px] text-muted">
        Top 3 drivers shown; remaining features omitted.
      </figcaption>
    </figure>
  );
}
