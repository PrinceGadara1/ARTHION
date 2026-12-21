"use client";

import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { useReducedMotion } from "motion/react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { GlassCard } from "@/components/motion";
import { formatPct, formatPrice } from "@/lib/format";
import type { components } from "@/types/api";

type NiftyMacroResponse = components["schemas"]["NiftyMacroResponse"];
type MacroFactorCard = components["schemas"]["MacroFactorCard"];

const CAUTION_KEYS = new Set(["INDIAVIX", "BRENT"]);

function formatFlowCrore(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  const absFormatted = new Intl.NumberFormat("en-IN", {
    maximumFractionDigits: 0,
  }).format(Math.abs(value));
  if (Math.round(value) === 0) return "₹0 cr";
  return value > 0 ? `+₹${absFormatted} cr` : `-₹${absFormatted} cr`;
}

function formatShortDate(iso: string): string {
  if (iso.length >= 10) {
    return `${iso.slice(8, 10)}/${iso.slice(5, 7)}`;
  }
  return iso;
}

function SparkTooltip({
  active,
  payload,
  unit,
}: {
  active?: boolean;
  payload?: Array<{ payload: { date: string; value: number } }>;
  unit: string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0].payload;
  return (
    <div className="rounded-lg border border-border bg-card/95 px-2.5 py-1.5 text-[11px] shadow-md backdrop-blur-md">
      <div className="font-mono text-muted">{pt.date}</div>
      <div className="font-mono font-semibold tabular-nums text-foreground">
        {formatPrice(pt.value)} {unit}
      </div>
    </div>
  );
}

function FlowsTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{
    payload: { trade_date: string; fii_net: number | null; dii_net: number | null };
  }>;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0].payload;
  return (
    <div className="rounded-lg border border-border bg-card/95 px-3 py-2 text-[11px] shadow-md backdrop-blur-md">
      <div className="mb-1 font-mono text-muted">{row.trade_date}</div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-muted">FII net</span>
        <span
          className={`font-mono font-semibold tabular-nums ${
            (row.fii_net ?? 0) >= 0 ? "text-positive" : "text-negative"
          }`}
        >
          {formatFlowCrore(row.fii_net)}
        </span>
      </div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-muted">DII net</span>
        <span
          className={`font-mono font-semibold tabular-nums ${
            (row.dii_net ?? 0) >= 0 ? "text-positive" : "text-negative"
          }`}
        >
          {formatFlowCrore(row.dii_net)}
        </span>
      </div>
    </div>
  );
}

function MacroCard({
  card,
  animate,
}: {
  card: MacroFactorCard;
  animate: boolean;
}) {
  const isCaution = CAUTION_KEYS.has(card.key.toUpperCase());
  const chg = card.change_pct;
  const hasChg = typeof chg === "number" && Number.isFinite(chg);
  const isUp = hasChg && chg > 0;
  const isDown = hasChg && chg < 0;

  const Icon = isUp ? ArrowUpRight : isDown ? ArrowDownRight : Minus;

  // Per spec: for India VIX and Brent, a rise is caution/neutral -> use accent, not green/red.
  const strokeColor = isCaution
    ? "rgb(var(--accent))"
    : isUp
      ? "rgb(var(--positive))"
      : isDown
        ? "rgb(var(--negative))"
        : "rgb(var(--muted))";

  const chipStyle = isCaution
    ? "border-accent/40 bg-accent/15 text-accent"
    : isUp
      ? "border-positive/40 bg-positive/15 text-positive"
      : isDown
        ? "border-negative/40 bg-negative/15 text-negative"
        : "border-border bg-background/50 text-muted";

  const gradId = `macro-grad-${card.key}`;
  const data = card.series ?? [];

  return (
    <GlassCard className="flex flex-col justify-between p-4" hoverLift>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-xs font-semibold text-foreground">{card.label}</div>
          <div className="font-mono text-[10px] text-muted">{card.as_of}</div>
        </div>
        <span
          className={`inline-flex shrink-0 items-center gap-0.5 rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums ${chipStyle}`}
        >
          <Icon className="h-3 w-3" aria-hidden="true" />
          {hasChg ? formatPct(chg, 2) : "—"}
        </span>
      </div>

      <div className="mt-2 flex items-baseline gap-1.5">
        <span className="font-mono text-2xl font-semibold tabular-nums text-foreground">
          {formatPrice(card.latest)}
        </span>
        <span className="text-[11px] text-muted">{card.unit}</span>
      </div>

      <div className="mt-3 h-16 w-full">
        {data.length >= 2 ? (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data} margin={{ top: 4, right: 2, left: 2, bottom: 2 }}>
              <defs>
                <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={strokeColor} stopOpacity={0.35} />
                  <stop offset="95%" stopColor={strokeColor} stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <YAxis domain={["dataMin", "dataMax"]} hide />
              <Tooltip content={<SparkTooltip unit={card.unit} />} />
              <Area
                type="monotone"
                dataKey="value"
                stroke={strokeColor}
                strokeWidth={1.75}
                fill={`url(#${gradId})`}
                dot={false}
                isAnimationActive={animate}
                animationDuration={750}
              />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-full items-center text-[11px] text-muted">
            Insufficient history
          </div>
        )}
      </div>
    </GlassCard>
  );
}

export default function MacroCharts({ macro }: { macro: NiftyMacroResponse }) {
  const prefersReduced = useReducedMotion();
  const animate = !prefersReduced;
  const cards = macro.cards ?? [];
  const flows = macro.flows ?? [];
  const summary = macro.flows_summary;

  return (
    <div className="space-y-4">
      {cards.length > 0 ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {cards.map((card) => (
            <MacroCard key={card.key} card={card} animate={animate} />
          ))}
        </div>
      ) : (
        <GlassCard className="p-5 text-sm text-muted">
          No macro factor series available.
        </GlassCard>
      )}

      <GlassCard className="p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold tracking-tight text-foreground">
              FII &amp; DII Cash Flows
            </h3>
            <p className="mt-0.5 text-xs text-muted">
              Last 10 sessions net institutional flow in INR crore (positive = net buy).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <div className="rounded-lg border border-border/80 bg-background/50 px-3 py-1.5">
              <span className="mr-1.5 text-[11px] text-muted">FII 5d</span>
              <span
                className={`font-mono font-semibold tabular-nums ${
                  (summary?.fii_net_5d ?? 0) > 0
                    ? "text-positive"
                    : (summary?.fii_net_5d ?? 0) < 0
                      ? "text-negative"
                      : "text-muted"
                }`}
              >
                {formatFlowCrore(summary?.fii_net_5d)}
              </span>
            </div>
            <div className="rounded-lg border border-border/80 bg-background/50 px-3 py-1.5">
              <span className="mr-1.5 text-[11px] text-muted">DII 5d</span>
              <span
                className={`font-mono font-semibold tabular-nums ${
                  (summary?.dii_net_5d ?? 0) > 0
                    ? "text-positive"
                    : (summary?.dii_net_5d ?? 0) < 0
                      ? "text-negative"
                      : "text-muted"
                }`}
              >
                {formatFlowCrore(summary?.dii_net_5d)}
              </span>
            </div>
          </div>
        </div>

        {flows.length > 0 ? (
          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={flows}
                margin={{ top: 8, right: 8, left: 4, bottom: 0 }}
                barGap={2}
              >
                <XAxis
                  dataKey="trade_date"
                  tickFormatter={formatShortDate}
                  tick={{ fill: "rgb(var(--muted))", fontSize: 11 }}
                  axisLine={{ stroke: "rgb(var(--border))" }}
                  tickLine={false}
                />
                <YAxis
                  tickFormatter={(v: number) => `${Math.round(v / 1000)}k`}
                  tick={{ fill: "rgb(var(--muted))", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  width={42}
                />
                <ReferenceLine y={0} stroke="rgb(var(--border))" />
                <Tooltip content={<FlowsTooltip />} cursor={{ fill: "rgb(var(--foreground) / 0.04)" }} />
                <Bar
                  dataKey="fii_net"
                  name="FII net"
                  radius={[3, 3, 0, 0]}
                  isAnimationActive={animate}
                  animationDuration={650}
                >
                  {flows.map((entry) => (
                    <Cell
                      key={`fii-${entry.trade_date}`}
                      fill={
                        (entry.fii_net ?? 0) >= 0
                          ? "rgb(var(--positive))"
                          : "rgb(var(--negative))"
                      }
                      fillOpacity={0.9}
                    />
                  ))}
                </Bar>
                <Bar
                  dataKey="dii_net"
                  name="DII net"
                  radius={[3, 3, 0, 0]}
                  isAnimationActive={animate}
                  animationDuration={650}
                >
                  {flows.map((entry) => (
                    <Cell
                      key={`dii-${entry.trade_date}`}
                      fill={
                        (entry.dii_net ?? 0) >= 0
                          ? "rgb(var(--positive))"
                          : "rgb(var(--negative))"
                      }
                      fillOpacity={0.48}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="mt-4 text-sm text-muted">
            No FII/DII flow data available.
          </p>
        )}

        <div className="mt-3 flex items-center gap-4 text-[11px] text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-positive/90" aria-hidden="true" />
            <span>Stronger fill: FII net (mint + / coral −)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-positive/50" aria-hidden="true" />
            <span>Softer fill: DII net</span>
          </span>
        </div>
      </GlassCard>
    </div>
  );
}
