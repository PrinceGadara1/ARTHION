import { describe, expect, it } from "vitest";

import { buildTreemap, type ScreenerUniverseItem } from "@/lib/treemap";

function stock(
  symbol: string,
  sector: string,
  market_cap: number | null,
  day_change_pct: number | null = 0.5
): ScreenerUniverseItem {
  return {
    symbol,
    sector,
    close: 1000,
    day_change_pct,
    market_cap,
    pe_ratio: 20,
    signal: "HOLD",
    confidence: 0.5,
    risk_rating: "Medium",
    sentiment_score_7d: null,
    sentiment_trend: null,
    n_articles_7d: null,
  };
}

function overlaps(
  a: { x: number; y: number; width: number; height: number },
  b: { x: number; y: number; width: number; height: number },
  eps = 1e-6
): boolean {
  const ax2 = a.x + a.width;
  const ay2 = a.y + a.height;
  const bx2 = b.x + b.width;
  const by2 = b.y + b.height;
  return a.x < bx2 - eps && ax2 > b.x + eps && a.y < by2 - eps && ay2 > b.y + eps;
}

describe("buildTreemap", () => {
  it("returns empty layout for empty input or invalid dimensions", () => {
    expect(buildTreemap([], 800, 400)).toEqual({
      sectors: [],
      tiles: [],
      usedEqualFallback: false,
    });
    expect(buildTreemap([stock("TCS", "IT", 1e12)], 0, 400).tiles).toEqual([]);
    expect(buildTreemap([stock("TCS", "IT", 1e12)], 800, -10).tiles).toEqual([]);
    expect(buildTreemap([stock("TCS", "IT", 1e12)], Number.NaN, 400).tiles).toEqual([]);
  });

  it("produces tile areas proportional to market_cap with zero overlaps", () => {
    const rows = [
      stock("BIG", "IT", 4_000_000_000_000, 1.5),
      stock("SMALL", "IT", 1_000_000_000_000, -1.2),
    ];
    const layout = buildTreemap(rows, 1000, 500, {
      paddingTop: 0,
      paddingOuter: 0,
      paddingInner: 0,
    });

    expect(layout.usedEqualFallback).toBe(false);
    expect(layout.sectors).toHaveLength(1);
    expect(layout.tiles).toHaveLength(2);

    const big = layout.tiles.find((t) => t.symbol === "BIG")!;
    const small = layout.tiles.find((t) => t.symbol === "SMALL")!;
    const ratio = (big.width * big.height) / (small.width * small.height);
    expect(ratio).toBeCloseTo(4, 2);
    expect(overlaps(big, small)).toBe(false);
  });

  it("never overlaps tiles across multiple sectors and stays within bounds", () => {
    const rows = [
      stock("RELIANCE", "Energy", 16e12, 1.1),
      stock("ONGC", "Energy", 3e12, -0.4),
      stock("TCS", "IT", 14e12, 0.8),
      stock("INFY", "IT", 6e12, -1.5),
      stock("WIPRO", "IT", 2.5e12, 0.2),
      stock("HDFCBANK", "Financial Services", 13e12, 0.5),
      stock("ICICIBANK", "Financial Services", 9e12, 2.0),
    ];
    const w = 960;
    const h = 480;
    const layout = buildTreemap(rows, w, h);

    expect(layout.tiles).toHaveLength(rows.length);
    expect(layout.sectors).toHaveLength(3);

    for (let i = 0; i < layout.tiles.length; i += 1) {
      const a = layout.tiles[i];
      expect(Number.isFinite(a.x)).toBe(true);
      expect(Number.isFinite(a.y)).toBe(true);
      expect(Number.isFinite(a.width)).toBe(true);
      expect(Number.isFinite(a.height)).toBe(true);
      expect(a.x).toBeGreaterThanOrEqual(-1e-6);
      expect(a.y).toBeGreaterThanOrEqual(-1e-6);
      expect(a.x + a.width).toBeLessThanOrEqual(w + 1e-6);
      expect(a.y + a.height).toBeLessThanOrEqual(h + 1e-6);
      for (let j = i + 1; j < layout.tiles.length; j += 1) {
        expect(overlaps(a, layout.tiles[j])).toBe(false);
      }
    }
  });

  it("falls back to equal tiles with no NaN when all market_cap values are null", () => {
    const rows = [
      stock("A", "IT", null, 1.0),
      stock("B", "IT", null, -1.0),
      stock("C", "IT", null, 0.0),
      stock("D", "IT", null, 2.0),
    ];
    const layout = buildTreemap(rows, 800, 400, {
      paddingTop: 0,
      paddingOuter: 0,
      paddingInner: 0,
    });

    expect(layout.usedEqualFallback).toBe(true);
    expect(layout.tiles).toHaveLength(4);

    const areas = layout.tiles.map((t) => t.width * t.height);
    for (const area of areas) {
      expect(Number.isFinite(area)).toBe(true);
      expect(area).toBeCloseTo(80000, 1);
    }
    expect(layout.tiles.every((t) => t.usedFallbackWeight)).toBe(true);
  });

  it("gives a valid positive median fallback weight to a single missing cap", () => {
    const rows = [
      stock("TCS", "IT", 14e12, 0.5),
      stock("INFY", "IT", 6e12, -0.5),
      stock("LTIM", "IT", null, null),
    ];
    const layout = buildTreemap(rows, 900, 300, {
      paddingTop: 0,
      paddingOuter: 0,
      paddingInner: 0,
    });

    expect(layout.usedEqualFallback).toBe(false);
    const ltim = layout.tiles.find((t) => t.symbol === "LTIM")!;
    expect(ltim.usedFallbackWeight).toBe(true);
    expect(ltim.marketCap).toBeNull();
    expect(ltim.width * ltim.height).toBeGreaterThan(0);
    expect(Number.isFinite(ltim.width)).toBe(true);
    expect(Number.isFinite(ltim.height)).toBe(true);
  });
});
