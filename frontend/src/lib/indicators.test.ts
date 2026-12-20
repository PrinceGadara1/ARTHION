import { describe, expect, it } from "vitest";

import { ema, macd, rsi, sma } from "@/lib/indicators";

// Real 60 daily closes for RELIANCE ending 2026-12-16T18:30:00Z, paired with
// backend src/analytics/indicators.py outputs computed on this exact slice.
const RELIANCE_60_CLOSES = [
  1240.4, 1248.0, 1219.2, 1226.0, 1197.6, 1182.0, 1187.0, 1167.7, 1186.4, 1218.0,
  1207.7, 1178.0, 1170.3, 1158.9, 1166.7, 1174.6, 1215.0, 1211.2, 1202.0, 1209.0,
  1184.5, 1190.0, 1201.8, 1196.2, 1158.0, 1167.4, 1164.9, 1300.0, 1307.9, 1311.0,
  1313.4, 1320.0, 1324.0, 1324.4, 1335.4, 1339.7, 1339.7, 1344.8, 1367.0, 1363.0,
  1375.6, 1377.5, 1351.0, 1373.9, 1396.2, 1382.6, 1383.4, 1369.1, 1349.1, 1335.7,
  1341.6, 1339.0, 1327.1, 1324.9, 1278.8, 1284.7, 1283.7, 1271.0, 1240.0, 1244.0,
];

const BACKEND_EXPECTED = {
  rsi_14: 32.5525,
  macd: -13.0589,
  signal: 3.1436,
  hist: -16.2025,
};

describe("sma", () => {
  it("computes known small examples with aligned warm-up nulls", () => {
    expect(sma([1, 2, 3, 4, 5], 3)).toEqual([null, null, 2, 3, 4]);
    expect(sma([10, 20, 30, 40], 2)).toEqual([null, 15, 25, 35]);
  });

  it("handles period of 1 without warm-up nulls", () => {
    expect(sma([5, 10, 15], 1)).toEqual([5, 10, 15]);
  });

  it("returns all nulls when period is larger than data length", () => {
    expect(sma([10, 20, 30], 5)).toEqual([null, null, null]);
    expect(sma([10], 20)).toEqual([null]);
  });

  it("returns empty array for empty input and handles non-finite/null entries", () => {
    expect(sma([], 3)).toEqual([]);
    expect(sma([1, 2, null, 4, 5, 6], 2)).toEqual([
      null,
      1.5,
      null,
      null,
      4.5,
      5.5,
    ]);
    expect(sma([1, Number.NaN, 3, 4], 2)).toEqual([null, null, null, 3.5]);
  });

  it("returns all nulls for invalid periods", () => {
    expect(sma([1, 2, 3], 0)).toEqual([null, null, null]);
    expect(sma([1, 2, 3], -2)).toEqual([null, null, null]);
    expect(sma([1, 2, 3], 1.5)).toEqual([null, null, null]);
  });
});

describe("ema", () => {
  it("matches hand-checked SMA-seeded EMA values for a short series", () => {
    // period = 3 -> k = 2 / (3 + 1) = 0.5
    // seed at idx 2 = (10 + 12 + 14) / 3 = 12
    // idx 3 = 16 * 0.5 + 12 * 0.5 = 14
    // idx 4 = 18 * 0.5 + 14 * 0.5 = 16
    expect(ema([10, 12, 14, 16, 18], 3)).toEqual([null, null, 12, 14, 16]);
  });

  it("returns all nulls when period exceeds length or input is empty", () => {
    expect(ema([], 3)).toEqual([]);
    expect(ema([1, 2], 5)).toEqual([null, null]);
    expect(ema([1, 2, 3], 0)).toEqual([null, null, null]);
  });
});

describe("macd", () => {
  it("computes hand-checked short MACD(2, 4, 2) with exact warm-up nulls", () => {
    const out = macd([10, 11, 12, 13, 14, 15], 2, 4, 2);
    // slow=4 -> macd starts at index 3; signal=2 -> signal & hist start at index 4
    expect(out.macd.slice(0, 3)).toEqual([null, null, null]);
    expect(out.macd[3]).not.toBeNull();
    expect(out.signal.slice(0, 4)).toEqual([null, null, null, null]);
    expect(out.hist.slice(0, 4)).toEqual([null, null, null, null]);
    expect(out.signal[4]).not.toBeNull();
    expect(out.hist[5]).toBeCloseTo((out.macd[5] as number) - (out.signal[5] as number), 10);
  });

  it("returns all nulls when series is shorter than slow period", () => {
    const out = macd([10, 11, 12, 13], 12, 26, 9);
    expect(out.macd).toEqual([null, null, null, null]);
    expect(out.signal).toEqual([null, null, null, null]);
    expect(out.hist).toEqual([null, null, null, null]);
  });
});

describe("rsi", () => {
  it("computes hand-checked Wilder RSI(3) on a short series", () => {
    // prices: [10, 12, 11, 14, 13] -> deltas: [+2, -1, +3, -1]
    // seed at idx 3 (first 3 deltas): avgGain = 5/3, avgLoss = 1/3 -> RS = 5 -> RSI = 83.3333
    // idx 4 (delta -1): avgGain = (5/3 * 2 + 0)/3 = 10/9, avgLoss = (1/3 * 2 + 1)/3 = 5/9 -> RS = 2 -> RSI = 66.6667
    const out = rsi([10, 12, 11, 14, 13], 3);
    expect(out.slice(0, 3)).toEqual([null, null, null]);
    expect(out[3]).toBeCloseTo(100 - 100 / 6, 6);
    expect(out[4]).toBeCloseTo(100 - 100 / 3, 6);
  });

  it("handles constant, strictly rising, and strictly falling series", () => {
    const flat = rsi(new Array(20).fill(100), 14);
    expect(flat.slice(0, 14)).toEqual(new Array(14).fill(null));
    expect(flat.slice(14)).toEqual(new Array(6).fill(50));

    const up = rsi(Array.from({ length: 20 }, (_, i) => 100 + i), 14);
    expect(up[19]).toBe(100);

    const down = rsi(Array.from({ length: 20 }, (_, i) => 200 - i), 14);
    expect(down[19]).toBe(0);
  });

  it("returns all nulls when data length <= period", () => {
    expect(rsi([10, 11, 12], 14)).toEqual([null, null, null]);
    expect(rsi([], 14)).toEqual([]);
  });
});

describe("backend cross-check (RELIANCE 60 closes)", () => {
  it("matches backend RSI(14) and MACD(12,26,9) within 0.5 tolerance", () => {
    const rsiSeries = rsi(RELIANCE_60_CLOSES, 14);
    const macdSeries = macd(RELIANCE_60_CLOSES, 12, 26, 9);

    const lastRsi = rsiSeries[rsiSeries.length - 1] as number;
    const lastMacd = macdSeries.macd[macdSeries.macd.length - 1] as number;
    const lastSignal = macdSeries.signal[macdSeries.signal.length - 1] as number;
    const lastHist = macdSeries.hist[macdSeries.hist.length - 1] as number;

    expect(Math.abs(lastRsi - BACKEND_EXPECTED.rsi_14)).toBeLessThanOrEqual(0.5);
    expect(Math.abs(lastMacd - BACKEND_EXPECTED.macd)).toBeLessThanOrEqual(0.5);
    expect(Math.abs(lastSignal - BACKEND_EXPECTED.signal)).toBeLessThanOrEqual(0.5);
    expect(Math.abs(lastHist - BACKEND_EXPECTED.hist)).toBeLessThanOrEqual(0.5);
  });
});
