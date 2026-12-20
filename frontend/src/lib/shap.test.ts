import { describe, expect, it } from "vitest";

import { computeWaterfallLayout, parseDrivers } from "@/lib/shap";

describe("parseDrivers", () => {
  it("parses valid full driver entries", () => {
    const input = [
      {
        feature: "rsi_14",
        value: 61.4,
        shap: 0.14,
        share_pct: 42.5,
        direction: "positive",
      },
      {
        feature: "vol_20d",
        value: 0.021,
        shap: -0.09,
        share_pct: 27.3,
        direction: "negative",
      },
    ];

    expect(parseDrivers(input)).toEqual(input);
  });

  it("accepts partial entries missing optional metadata fields", () => {
    expect(
      parseDrivers([
        { feature: "rsi_14", shap: 0.14 },
        { feature: "vol_20d", shap: -0.08, value: null },
        { feature: "flat_feat", shap: 0 },
      ])
    ).toEqual([
      {
        feature: "rsi_14",
        value: null,
        shap: 0.14,
        share_pct: null,
        direction: "positive",
      },
      {
        feature: "vol_20d",
        value: null,
        shap: -0.08,
        share_pct: null,
        direction: "negative",
      },
      {
        feature: "flat_feat",
        value: null,
        shap: 0,
        share_pct: null,
        direction: "neutral",
      },
    ]);
  });

  it("drops malformed and garbage entries without throwing", () => {
    const result = parseDrivers([
      { feature: 1 },
      { feature: "rsi_14", shap: "0.14" },
      { feature: "   ", shap: 0.2 },
      { feature: "nan_feat", shap: Number.NaN },
      { feature: "inf_feat", shap: Number.POSITIVE_INFINITY },
      { feature: "bad_val", shap: 0.1, value: "not-a-number" },
      null,
      undefined,
      "garbage",
      42,
      { feature: "macd_hist", value: 1.2, shap: -0.05, share_pct: 18 },
    ]);

    expect(result).toEqual([
      {
        feature: "macd_hist",
        value: 1.2,
        shap: -0.05,
        share_pct: 18,
        direction: "negative",
      },
    ]);
  });

  it("returns empty array for null, undefined, or non-array inputs", () => {
    expect(parseDrivers(null)).toEqual([]);
    expect(parseDrivers(undefined)).toEqual([]);
    expect(parseDrivers({})).toEqual([]);
    expect(parseDrivers("drivers")).toEqual([]);
    expect(parseDrivers(123)).toEqual([]);
  });
});

describe("computeWaterfallLayout", () => {
  it("handles empty drivers safely", () => {
    const layout = computeWaterfallLayout([], 200);
    expect(layout.bars).toEqual([]);
    expect(layout.domain).toEqual([-1, 1]);
    expect(layout.zeroX).toBe(100);
    expect(layout.totalShap).toBe(0);
  });

  it("handles all-zero shap values with zero-width bars centered on 0", () => {
    const layout = computeWaterfallLayout(
      [
        {
          feature: "a",
          value: 1,
          shap: 0,
          share_pct: 0,
          direction: "neutral",
        },
        {
          feature: "b",
          value: 2,
          shap: 0,
          share_pct: 0,
          direction: "neutral",
        },
      ],
      200
    );

    expect(layout.domain).toEqual([-1, 1]);
    expect(layout.zeroX).toBe(100);
    expect(layout.bars).toHaveLength(3);
    for (const bar of layout.bars) {
      expect(bar.x).toBeCloseTo(100);
      expect(bar.width).toBeCloseTo(0);
      expect(bar.sign).toBe("neutral");
    }
    expect(layout.bars[2].label).toBe("Net of top drivers");
    expect(layout.bars[2].isTotal).toBe(true);
  });

  it("handles all-negative shap values stepping left from zero", () => {
    const layout = computeWaterfallLayout(
      [
        {
          feature: "small_neg",
          value: 0,
          shap: -0.1,
          share_pct: 25,
          direction: "negative",
        },
        {
          feature: "big_neg",
          value: 0,
          shap: -0.3,
          share_pct: 75,
          direction: "negative",
        },
      ],
      400
    );

    // Domain is [-0.4, 0], zero is at x = 400
    expect(layout.domain).toEqual([-0.4, 0]);
    expect(layout.zeroX).toBeCloseTo(400);
    expect(layout.totalShap).toBeCloseTo(-0.4);
    expect(layout.bars).toHaveLength(3);

    // Sorted by |shap| desc: big_neg (-0.3) then small_neg (-0.1) then Net (-0.4)
    expect(layout.bars[0].feature).toBe("big_neg");
    expect(layout.bars[0].x).toBeCloseTo(100);
    expect(layout.bars[0].width).toBeCloseTo(300);

    expect(layout.bars[1].feature).toBe("small_neg");
    expect(layout.bars[1].x).toBeCloseTo(0);
    expect(layout.bars[1].width).toBeCloseTo(100);

    expect(layout.bars[2].label).toBe("Net of top drivers");
    expect(layout.bars[2].x).toBeCloseTo(0);
    expect(layout.bars[2].width).toBeCloseTo(400);
    expect(layout.bars[2].sign).toBe("negative");
  });

  it("handles mixed positive and negative values crossing zero", () => {
    const layout = computeWaterfallLayout(
      [
        {
          feature: "up",
          value: 1,
          shap: 0.2,
          share_pct: 28.6,
          direction: "positive",
        },
        {
          feature: "down",
          value: 2,
          shap: -0.5,
          share_pct: 71.4,
          direction: "negative",
        },
      ],
      500
    );

    // Sorted by |shap| desc: -0.5 then +0.2 -> running: 0 -> -0.5 -> -0.3
    // Domain: [-0.5, 0], scale: -0.5 => 0, 0 => 500
    expect(layout.domain).toEqual([-0.5, 0]);
    expect(layout.zeroX).toBeCloseTo(500);
    expect(layout.totalShap).toBeCloseTo(-0.3);

    expect(layout.bars[0].feature).toBe("down");
    expect(layout.bars[0].x).toBeCloseTo(0);
    expect(layout.bars[0].width).toBeCloseTo(500);
    expect(layout.bars[0].sign).toBe("negative");

    expect(layout.bars[1].feature).toBe("up");
    expect(layout.bars[1].x).toBeCloseTo(0);
    expect(layout.bars[1].width).toBeCloseTo(200);
    expect(layout.bars[1].sign).toBe("positive");

    expect(layout.bars[2].label).toBe("Net of top drivers");
    expect(layout.bars[2].x).toBeCloseTo(200);
    expect(layout.bars[2].width).toBeCloseTo(300);
    expect(layout.bars[2].isTotal).toBe(true);
    expect(layout.bars[2].sign).toBe("negative");
  });

  it("handles mixed values spanning both negative and positive sides of zero", () => {
    const layout = computeWaterfallLayout(
      [
        {
          feature: "neg",
          value: 1,
          shap: -0.2,
          share_pct: 25,
          direction: "negative",
        },
        {
          feature: "pos",
          value: 2,
          shap: 0.6,
          share_pct: 75,
          direction: "positive",
        },
        {
          feature: "neg2",
          value: 3,
          shap: -0.5,
          share_pct: 38,
          direction: "negative",
        },
      ],
      700
    );

    // Ordered: +0.6 (0 -> 0.6), -0.5 (0.6 -> 0.1), -0.2 (0.1 -> -0.1), Net (-0.1)
    expect(layout.domain[0]).toBeCloseTo(-0.1);
    expect(layout.domain[1]).toBeCloseTo(0.6);
    expect(layout.zeroX).toBeCloseTo(100);
    expect(layout.bars[0].x).toBeCloseTo(100);
    expect(layout.bars[0].width).toBeCloseTo(600);
    expect(layout.bars[1].x).toBeCloseTo(200);
    expect(layout.bars[1].width).toBeCloseTo(500);
    expect(layout.bars[2].x).toBeCloseTo(0);
    expect(layout.bars[2].width).toBeCloseTo(200);
    expect(layout.bars[3].x).toBeCloseTo(0);
    expect(layout.bars[3].width).toBeCloseTo(100);
  });
});
