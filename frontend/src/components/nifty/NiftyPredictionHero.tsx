"use client";

import { AlertTriangle, Sparkles, TrendingDown, TrendingUp } from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import { z } from "zod";

import { AnimatedNumber, GlassCard, MoodSetter, Reveal } from "@/components/motion";
import { formatPct } from "@/lib/format";
import type { components } from "@/types/api";

type NiftyPredictionResponse = components["schemas"]["NiftyPredictionResponse"];

const driverItemSchema = z.object({
  feature: z.string().min(1),
  shap: z.number().finite(),
  value: z.number().finite().nullable().optional(),
  direction: z.string().nullable().optional(),
});

const driversPayloadSchema = z.union([
  z.array(driverItemSchema),
  z.object({
    top_drivers: z.array(driverItemSchema),
    calendar_note: z.string().nullable().optional(),
    calendar_share: z.number().finite().nullable().optional(),
  }),
]);

export interface ParsedDrivers {
  items: Array<z.infer<typeof driverItemSchema>>;
  calendarNote: string | null;
}

function parseNiftyDrivers(raw: unknown): ParsedDrivers | null {
  const result = driversPayloadSchema.safeParse(raw);
  if (!result.success) return null;
  if (Array.isArray(result.data)) {
    return result.data.length > 0 ? { items: result.data, calendarNote: null } : null;
  }
  return result.data.top_drivers.length > 0
    ? {
        items: result.data.top_drivers,
        calendarNote: result.data.calendar_note ?? null,
      }
    : null;
}

function humanizeFeature(feature: string): string {
  const labels: Record<string, string> = {
    nifty_ret_1d: "NIFTY 1d return",
    nifty_ret_5d: "NIFTY 5d return",
    nifty_ret_20d: "NIFTY 20d return",
    nifty_rsi_14: "NIFTY RSI (14)",
    nifty_vol_20d: "NIFTY 20d volatility",
    nifty_dist_ma50: "Distance from SMA 50",
    const_vw_ret_1d: "Constituent VW return",
    breadth_1d: "Market breadth (1d)",
    breadth_5d: "Market breadth (5d)",
    fii_z_5d: "FII flow z-score (5d)",
    dii_z_5d: "DII flow z-score (5d)",
    indiavix_level: "India VIX level",
    indiavix_chg_1d: "India VIX 1d change",
    usdinr_ret_1d: "USD/INR 1d change",
    brent_ret_1d: "Brent crude 1d change",
    spx_ret_1d: "S&P 500 1d return",
    day_of_week: "Day of week",
  };
  return labels[feature] ?? feature.replaceAll("_", " ");
}

function extractNarrativeSections(narrative: Record<string, unknown> | null | undefined): {
  headline: string | null;
  paragraphs: string[];
  caveat: string | null;
  model: string | null;
  promptVersion: string | null;
} | null {
  if (!narrative || typeof narrative !== "object") return null;

  const str = (key: string): string | null => {
    const val = narrative[key];
    return typeof val === "string" && val.trim().length > 0 ? val.trim() : null;
  };

  const headline = str("headline");
  const explanation = str("explanation");
  const caveat = str("caveat");
  const model = str("model");
  const promptVersion = str("prompt_version");

  const reserved = new Set([
    "headline",
    "explanation",
    "caveat",
    "disclaimer",
    "model",
    "prompt_version",
    "key_drivers",
  ]);
  const paragraphs: string[] = [];
  if (explanation) paragraphs.push(explanation);

  // Include any additional string fields from future prompt versions as plain text.
  for (const [key, val] of Object.entries(narrative)) {
    if (reserved.has(key)) continue;
    if (typeof val === "string" && val.trim().length > 0) {
      paragraphs.push(val.trim());
    }
  }

  if (!headline && paragraphs.length === 0 && !caveat) {
    return null;
  }
  return { headline, paragraphs, caveat, model, promptVersion };
}

const EASE = [0.22, 1, 0.36, 1] as const;

// Semicircle geometry: center (140, 130), radius 104, arc length = π * 104 ≈ 326.73
const GAUGE_RADIUS = 104;
const GAUGE_ARC_LENGTH = Math.PI * GAUGE_RADIUS;
const GAUGE_PATH = `M ${140 - GAUGE_RADIUS} 130 A ${GAUGE_RADIUS} ${GAUGE_RADIUS} 0 0 1 ${140 + GAUGE_RADIUS} 130`;

export function NiftyPredictionHero({
  prediction,
}: {
  prediction: NiftyPredictionResponse;
}) {
  const prefersReduced = useReducedMotion();
  const isUp = prediction.direction.toUpperCase() === "UP";
  const clampedProb = Math.max(0, Math.min(1, prediction.prob_up));
  const probPct = clampedProb * 100;
  const dashOffset = GAUGE_ARC_LENGTH * (1 - clampedProb);

  const confidencePct =
    typeof prediction.confidence === "number" && Number.isFinite(prediction.confidence)
      ? Math.max(0, Math.min(1, prediction.confidence)) * 100
      : null;

  const hasInterval =
    prediction.interval !== null &&
    prediction.interval !== undefined &&
    Number.isFinite(prediction.interval.low) &&
    Number.isFinite(prediction.interval.high);

  const bandLowPct = hasInterval
    ? Math.max(0, Math.min(100, prediction.interval!.low * 100))
    : probPct;
  const bandHighPct = hasInterval
    ? Math.max(bandLowPct, Math.min(100, prediction.interval!.high * 100))
    : probPct;

  const drivers = parseNiftyDrivers(prediction.drivers);
  const maxAbsShap = drivers
    ? Math.max(...drivers.items.map((d) => Math.abs(d.shap)), 1e-6)
    : 1;

  const narrative = extractNarrativeSections(prediction.narrative);

  const strokeToken = isUp ? "rgb(var(--positive))" : "rgb(var(--negative))";
  const directionClass = isUp ? "text-positive" : "text-negative";
  const DirectionIcon = isUp ? TrendingUp : TrendingDown;

  return (
    <section aria-labelledby="nifty-forecast-heading" className="space-y-4">
      <MoodSetter mood={isUp ? 1 : -1} />

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        {/* Hero Prediction Card */}
        <GlassCard className="p-5 sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <h1
                  id="nifty-forecast-heading"
                  className="text-xs font-semibold uppercase tracking-widest text-muted"
                >
                  NIFTY 50 Next-Day Forecast
                </h1>
                {prediction.is_stale ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-accent/40 bg-accent/15 px-2.5 py-0.5 text-[11px] font-medium text-accent">
                    <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                    Stale
                  </span>
                ) : null}
              </div>

              <div className="flex items-baseline gap-3">
                <span
                  className={`font-display text-6xl italic leading-none tracking-tight sm:text-7xl ${directionClass}`}
                >
                  {prediction.direction.toUpperCase()}
                </span>
                <DirectionIcon
                  className={`h-7 w-7 ${directionClass}`}
                  aria-hidden="true"
                />
              </div>

              <p className="text-sm text-muted">
                For trading date{" "}
                <span className="font-mono font-medium text-foreground">
                  {prediction.trade_date}
                </span>
                {prediction.model_version ? (
                  <span className="ml-2 font-mono text-xs text-muted/80">
                    ({prediction.model_version})
                  </span>
                ) : null}
              </p>
            </div>

            {confidencePct !== null ? (
              <div className="rounded-xl border border-border/80 bg-background/50 px-3.5 py-2 text-right">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                  Confidence
                </div>
                <div className="text-xl font-semibold text-foreground">
                  <AnimatedNumber
                    value={confidencePct}
                    format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
                  />
                  <span className="font-mono text-sm text-muted">%</span>
                </div>
              </div>
            ) : null}
          </div>

          {/* Semicircular SVG Gauge */}
          <div className="mt-4 flex flex-col items-center">
            <svg
              viewBox="0 0 280 154"
              className="w-full max-w-[300px]"
              role="img"
              aria-label={`Probability of UP move: ${probPct.toFixed(1)} percent`}
            >
              <defs>
                <linearGradient id="nifty-gauge-grad" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop
                    offset="0%"
                    stopColor={isUp ? "rgb(var(--accent))" : "rgb(var(--negative))"}
                  />
                  <stop offset="100%" stopColor={strokeToken} />
                </linearGradient>
              </defs>

              <path
                d={GAUGE_PATH}
                fill="none"
                stroke="rgb(var(--border))"
                strokeWidth="16"
                strokeLinecap="round"
              />

              {prefersReduced ? (
                <path
                  d={GAUGE_PATH}
                  fill="none"
                  stroke="url(#nifty-gauge-grad)"
                  strokeWidth="16"
                  strokeLinecap="round"
                  strokeDasharray={GAUGE_ARC_LENGTH}
                  strokeDashoffset={dashOffset}
                />
              ) : (
                <m.path
                  d={GAUGE_PATH}
                  fill="none"
                  stroke="url(#nifty-gauge-grad)"
                  strokeWidth="16"
                  strokeLinecap="round"
                  strokeDasharray={GAUGE_ARC_LENGTH}
                  initial={{ strokeDashoffset: GAUGE_ARC_LENGTH }}
                  animate={{ strokeDashoffset: dashOffset }}
                  transition={{ duration: 0.9, ease: EASE }}
                />
              )}

              {/* 50% midpoint tick */}
              <line
                x1="140"
                y1="14"
                x2="140"
                y2="34"
                stroke="rgb(var(--muted) / 0.45)"
                strokeWidth="2"
                strokeDasharray="2 2"
              />

              <text
                x="140"
                y="112"
                textAnchor="middle"
                className="fill-foreground font-mono text-3xl font-semibold"
              >
                {probPct.toFixed(1)}%
              </text>
              <text
                x="140"
                y="132"
                textAnchor="middle"
                className="fill-muted text-[11px] uppercase tracking-wider"
              >
                P(UP)
              </text>
              <text x="26" y="150" className="fill-muted font-mono text-[10px]">
                0%
              </text>
              <text
                x="140"
                y="12"
                textAnchor="middle"
                className="fill-muted font-mono text-[10px]"
              >
                50%
              </text>
              <text
                x="254"
                y="150"
                textAnchor="end"
                className="fill-muted font-mono text-[10px]"
              >
                100%
              </text>
            </svg>
          </div>

          {/* Ensemble Spread Band (0-100%) */}
          {hasInterval ? (
            <div className="mt-3 space-y-2 rounded-xl border border-border/70 bg-background/40 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-foreground">
                  Ensemble spread
                </span>
                <span className="font-mono tabular-nums text-muted">
                  {bandLowPct.toFixed(1)}% – {bandHighPct.toFixed(1)}%
                </span>
              </div>

              <div
                role="img"
                className="relative h-3.5 w-full rounded-full bg-border/60"
                aria-label={`Ensemble spread from ${bandLowPct.toFixed(1)} percent to ${bandHighPct.toFixed(1)} percent around ${probPct.toFixed(1)} percent`}
              >
                <div
                  className="absolute inset-y-0 rounded-full bg-accent/45 ring-1 ring-accent/70"
                  style={{
                    left: `${bandLowPct}%`,
                    width: `${Math.max(1.5, bandHighPct - bandLowPct)}%`,
                  }}
                />
                <div
                  className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-foreground shadow-sm"
                  style={{ left: `${probPct}%` }}
                  aria-hidden="true"
                />
                <div
                  className="absolute inset-y-0 left-1/2 w-px bg-muted/50"
                  aria-hidden="true"
                />
              </div>

              <div className="flex justify-between font-mono text-[10px] tabular-nums text-muted">
                <span>0%</span>
                <span>50%</span>
                <span>100%</span>
              </div>

              <p className="text-[11px] leading-relaxed text-muted">
                This band reflects cross-seed model disagreement (±1 std across the XGBoost ensemble) — it is{" "}
                <span className="font-medium text-foreground">not</span> a statistical confidence interval.
              </p>
            </div>
          ) : null}

          <p className="mt-4 border-t border-border/60 pt-3 text-[11px] text-muted">
            {prediction.disclaimer}
          </p>
        </GlassCard>

        {/* Right column: Drivers + LLM Outlook */}
        <div className="flex flex-col gap-4">
          {drivers ? (
            <GlassCard className="p-5">
              <h2 className="text-xs font-semibold uppercase tracking-widest text-muted">
                Top Model Drivers (SHAP)
              </h2>
              <p className="mt-1 text-xs text-muted">
                Positive values push toward UP; negative values push toward DOWN.
              </p>

              <ul className="mt-3 space-y-2.5">
                {drivers.items.map((item) => {
                  const pct = Math.min(100, (Math.abs(item.shap) / maxAbsShap) * 100);
                  const positive = item.shap >= 0;
                  return (
                    <li key={item.feature} className="space-y-1">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="font-medium text-foreground">
                          {humanizeFeature(item.feature)}
                        </span>
                        <span
                          className={`font-mono font-medium tabular-nums ${
                            positive ? "text-positive" : "text-negative"
                          }`}
                        >
                          {positive ? "+" : ""}
                          {item.shap.toFixed(3)}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-border/60">
                          <div
                            className={`h-full rounded-full ${
                              positive ? "bg-positive/85" : "bg-negative/85"
                            }`}
                            style={{ width: `${Math.max(4, pct)}%` }}
                          />
                        </div>
                        {typeof item.value === "number" && Number.isFinite(item.value) ? (
                          <span className="w-16 text-right font-mono text-[10px] tabular-nums text-muted">
                            {Math.abs(item.value) < 1
                              ? formatPct(item.value * 100, 2)
                              : item.value.toFixed(2)}
                          </span>
                        ) : null}
                      </div>
                    </li>
                  );
                })}
              </ul>

              {drivers.calendarNote ? (
                <p className="mt-3 text-[11px] text-muted">{drivers.calendarNote}</p>
              ) : null}
            </GlassCard>
          ) : null}

          <Reveal delay={0.08} className="flex-1">
            <GlassCard className="flex h-full flex-col justify-between p-5">
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-widest text-muted">
                    <Sparkles className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                    Outlook
                  </h2>
                  {narrative?.model ? (
                    <span className="rounded-full border border-border bg-background/50 px-2 py-0.5 font-mono text-[10px] text-muted">
                      {narrative.model}
                    </span>
                  ) : null}
                </div>

                {narrative ? (
                  <div className="space-y-2.5 text-sm leading-relaxed text-foreground/90">
                    {narrative.headline ? (
                      <p className="font-display text-xl leading-snug text-foreground">
                        {narrative.headline}
                      </p>
                    ) : null}
                    {narrative.paragraphs.map((text, idx) => (
                      <p key={idx} className="text-xs leading-relaxed text-muted sm:text-[13px]">
                        {text}
                      </p>
                    ))}
                    {narrative.caveat ? (
                      <p className="rounded-lg border border-border/70 bg-background/40 px-3 py-2 text-[11px] text-muted">
                        {narrative.caveat}
                      </p>
                    ) : null}
                  </div>
                ) : (
                  <p className="text-sm text-muted">Outlook unavailable</p>
                )}
              </div>
            </GlassCard>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
