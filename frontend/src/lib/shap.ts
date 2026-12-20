import { scaleLinear } from "d3-scale";
import { z } from "zod";

export const shapDriverInputSchema = z.object({
  feature: z.string().trim().min(1),
  value: z.number().finite().nullable().optional(),
  shap: z.number().finite(),
  share_pct: z.number().finite().nullable().optional(),
  direction: z.string().trim().min(1).nullable().optional(),
});

export interface ShapDriver {
  feature: string;
  value: number | null;
  shap: number;
  share_pct: number | null;
  direction: string;
}

/**
 * Defensively parses untyped `drivers` JSON from OpenAPI (`unknown`).
 * Drops malformed entries and never throws on null, undefined, or garbage.
 */
export function parseDrivers(raw: unknown): ShapDriver[] {
  if (!Array.isArray(raw)) {
    return [];
  }

  const parsed: ShapDriver[] = [];
  for (const item of raw) {
    const result = shapDriverInputSchema.safeParse(item);
    if (!result.success) {
      continue;
    }
    const { feature, value, shap, share_pct, direction } = result.data;
    parsed.push({
      feature,
      value: value ?? null,
      shap,
      share_pct: share_pct ?? null,
      direction:
        direction ?? (shap > 0 ? "positive" : shap < 0 ? "negative" : "neutral"),
    });
  }

  return parsed;
}

export interface WaterfallBar {
  id: string;
  label: string;
  feature: string | null;
  value: number | null;
  share_pct: number | null;
  shap: number;
  start: number;
  end: number;
  x: number;
  width: number;
  sign: "positive" | "negative" | "neutral";
  isTotal: boolean;
}

export interface WaterfallLayout {
  bars: WaterfallBar[];
  domain: [number, number];
  zeroX: number;
  totalShap: number;
  ticks: number[];
}

export function getShapSign(value: number): "positive" | "negative" | "neutral" {
  if (value > 0) return "positive";
  if (value < 0) return "negative";
  return "neutral";
}

/**
 * Pure waterfall layout calculation using `d3-scale`'s `scaleLinear`.
 * Orders drivers by `|shap|` descending, steps cumulatively from 0,
 * and appends a final "Net of top drivers" summary bar anchored at 0.
 */
export function computeWaterfallLayout(
  drivers: readonly ShapDriver[],
  plotWidth: number
): WaterfallLayout {
  const safeWidth = Number.isFinite(plotWidth) && plotWidth > 0 ? plotWidth : 0;
  const ordered = [...drivers].sort(
    (a, b) => Math.abs(b.shap) - Math.abs(a.shap)
  );

  interface RawStep {
    id: string;
    label: string;
    feature: string | null;
    value: number | null;
    share_pct: number | null;
    shap: number;
    start: number;
    end: number;
    isTotal: boolean;
  }

  const steps: RawStep[] = [];
  let running = 0;
  let minVal = 0;
  let maxVal = 0;

  for (let i = 0; i < ordered.length; i++) {
    const d = ordered[i];
    const start = running;
    const end = running + d.shap;
    running = end;
    minVal = Math.min(minVal, start, end);
    maxVal = Math.max(maxVal, start, end);

    steps.push({
      id: `${d.feature}-${i}`,
      label: d.feature,
      feature: d.feature,
      value: d.value,
      share_pct: d.share_pct,
      shap: d.shap,
      start,
      end,
      isTotal: false,
    });
  }

  const totalShap = running;
  minVal = Math.min(minVal, 0, totalShap);
  maxVal = Math.max(maxVal, 0, totalShap);

  if (ordered.length > 0) {
    steps.push({
      id: "net-total",
      label: "Net of top drivers",
      feature: null,
      value: null,
      share_pct: null,
      shap: totalShap,
      start: 0,
      end: totalShap,
      isTotal: true,
    });
  }

  const domain: [number, number] =
    minVal === 0 && maxVal === 0 ? [-1, 1] : [minVal, maxVal];

  const xScale = scaleLinear().domain(domain).range([0, safeWidth]);
  const zeroX = xScale(0);
  const ticks = xScale.ticks(4);

  const bars: WaterfallBar[] = steps.map((step) => {
    const startX = xScale(step.start);
    const endX = xScale(step.end);
    const x = Math.min(startX, endX);
    const width = Math.abs(endX - startX);
    return {
      ...step,
      x,
      width,
      sign: getShapSign(step.shap),
    };
  });

  return {
    bars,
    domain,
    zeroX,
    totalShap,
    ticks,
  };
}
