"use client";

import { MoodSetter as BaseMoodSetter } from "@/components/motion/MoodSetter";
import { usePrice } from "@/stores/price-store";
import type { components } from "@/types/api";

type MarketIndexQuote = components["schemas"]["MarketIndexQuote"];

const MOOD_FULL_SCALE_PCT = 1.5;

interface MarketMoodSetterProps {
  indices: MarketIndexQuote[];
}

/**
 * Computes `--mood` in [-1, 1] from the NIFTY50 daily % change (preferring live
 * WS price over REST close) and updates `<html>` via `MoodSetter`.
 */
export function MoodSetter({ indices }: MarketMoodSetterProps) {
  const nifty = indices.find((item) => item.symbol === "NIFTY50");
  const liveTick = usePrice("NIFTY50");

  let pct = 0;
  if (nifty) {
    const livePrice = liveTick?.price;
    if (livePrice !== undefined && nifty.prev_close !== 0) {
      pct = ((livePrice - nifty.prev_close) / nifty.prev_close) * 100;
    } else if (Number.isFinite(nifty.change_pct)) {
      pct = nifty.change_pct;
    }
  }

  const mood = Math.max(-1, Math.min(1, pct / MOOD_FULL_SCALE_PCT));
  return <BaseMoodSetter mood={mood} />;
}
