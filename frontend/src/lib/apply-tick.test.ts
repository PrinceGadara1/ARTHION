import { describe, expect, it } from "vitest";

import { applyTick, type OhlcBar } from "@/lib/apply-tick";

const BASE_BARS: OhlcBar[] = [
  { time: "2026-12-16", open: 100, high: 105, low: 98, close: 102, volume: 1000 },
  { time: "2026-12-17", open: 102, high: 108, low: 101, close: 106, volume: 1200 },
];

describe("applyTick", () => {
  it("updates the last bar in place (immutably) when IST date matches", () => {
    const highRes = applyTick(
      BASE_BARS,
      { price: 112, ts: "2026-12-17T06:00:00Z" },
      "2026-12-17"
    );
    expect(highRes.changedIndex).toBe(1);
    expect(highRes.isNewBar).toBe(false);
    expect(highRes.bars).toHaveLength(2);
    expect(highRes.bars[1]).toEqual({
      time: "2026-12-17",
      open: 102,
      high: 112,
      low: 101,
      close: 112,
      volume: 1200,
    });
    // Original array is untouched
    expect(BASE_BARS[1].close).toBe(106);

    const lowRes = applyTick(
      BASE_BARS,
      { price: 99, ts: "2026-12-17T08:00:00Z" },
      "2026-12-17"
    );
    expect(lowRes.changedIndex).toBe(1);
    expect(lowRes.isNewBar).toBe(false);
    expect(lowRes.bars[1].low).toBe(99);
    expect(lowRes.bars[1].high).toBe(108);
    expect(lowRes.bars[1].close).toBe(99);
  });

  it("appends a new bar when tick IST date is later than last bar", () => {
    // 2026-12-17T18:35:00Z is 2026-12-18 00:05 IST
    const res = applyTick(
      BASE_BARS,
      { price: 110.5, ts: "2026-12-17T18:35:00Z" },
      "2026-12-18"
    );
    expect(res.changedIndex).toBe(2);
    expect(res.isNewBar).toBe(true);
    expect(res.bars).toHaveLength(3);
    expect(res.bars[2]).toEqual({
      time: "2026-12-18",
      open: 110.5,
      high: 110.5,
      low: 110.5,
      close: 110.5,
      volume: 0,
    });
  });

  it("falls back to nowIst when tick timestamp is null or missing", () => {
    const res = applyTick(BASE_BARS, { price: 109, ts: null }, "2026-12-18");
    expect(res.isNewBar).toBe(true);
    expect(res.changedIndex).toBe(2);
    expect(res.bars[2].time).toBe("2026-12-18");
  });

  it("ignores ticks older than the last bar date", () => {
    const res = applyTick(
      BASE_BARS,
      { price: 95, ts: "2026-12-10T06:00:00Z" },
      "2026-12-17"
    );
    expect(res.changedIndex).toBe(-1);
    expect(res.isNewBar).toBe(false);
    expect(res.bars).toBe(BASE_BARS);
  });

  it("ignores ticks with non-finite prices", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const res = applyTick(BASE_BARS, { price: bad, ts: "2026-12-17T06:00:00Z" }, "2026-12-17");
      expect(res.changedIndex).toBe(-1);
      expect(res.isNewBar).toBe(false);
      expect(res.bars).toBe(BASE_BARS);
    }
  });

  it("creates the first bar when bars is empty", () => {
    const res = applyTick([], { price: 250, ts: null }, "2026-12-18");
    expect(res.changedIndex).toBe(0);
    expect(res.isNewBar).toBe(true);
    expect(res.bars).toEqual([
      { time: "2026-12-18", open: 250, high: 250, low: 250, close: 250, volume: 0 },
    ]);
  });

  it("ignores ticks when neither ts nor nowIst yields a valid date", () => {
    const res = applyTick(BASE_BARS, { price: 110, ts: "not-a-date" }, "also-bad");
    expect(res.changedIndex).toBe(-1);
    expect(res.isNewBar).toBe(false);
  });
});
