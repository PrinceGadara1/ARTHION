import { describe, expect, it } from "vitest";

import {
  applyFilters,
  DEFAULT_FILTERS,
  getCapBucket,
  LARGE_CAP_MIN,
  MEGA_CAP_MIN,
  parseFilters,
  serializeFilters,
  type ScreenerFilters,
  type ScreenerUniverseItem,
} from "@/lib/screener-filters";

const ROWS: ScreenerUniverseItem[] = [
  {
    symbol: "RELIANCE",
    sector: "Energy",
    close: 1258.4,
    day_change_pct: 1.15,
    market_cap: 16_800_000_000_000, // 16.8 lakh cr (mega)
    pe_ratio: 20.5,
    signal: "BUY",
    confidence: 0.72,
    risk_rating: "Medium",
    sentiment_score_7d: 0.28,
    sentiment_trend: "improving",
    n_articles_7d: 6,
  },
  {
    symbol: "TCS",
    sector: "IT",
    close: 4120.0,
    day_change_pct: -0.5,
    market_cap: 14_900_000_000_000, // 14.9 lakh cr (mega)
    pe_ratio: 31.2,
    signal: "HOLD",
    confidence: 0.55,
    risk_rating: "Low",
    sentiment_score_7d: 0.01,
    sentiment_trend: "flat",
    n_articles_7d: 4,
  },
  {
    symbol: "INFY",
    sector: "IT",
    close: 1850.0,
    day_change_pct: 2.3,
    market_cap: 3_500_000_000_000, // 3.5 lakh cr (large)
    pe_ratio: 25.0,
    signal: "BUY",
    confidence: 0.64,
    risk_rating: "Low",
    sentiment_score_7d: -0.22,
    sentiment_trend: "deteriorating",
    n_articles_7d: 3,
  },
  {
    symbol: "TRENT",
    sector: "Consumer Durables",
    close: 6500.0,
    day_change_pct: -2.1,
    market_cap: 900_000_000_000, // 0.9 lakh cr (mid)
    pe_ratio: 98.4,
    signal: "SELL",
    confidence: 0.41,
    risk_rating: "High",
    sentiment_score_7d: null,
    sentiment_trend: null,
    n_articles_7d: null,
  },
  {
    symbol: "NULLCAP",
    sector: "Metals & Mining",
    close: 500.0,
    day_change_pct: 0,
    market_cap: null,
    pe_ratio: null,
    signal: null,
    confidence: null,
    risk_rating: "Unknown",
    sentiment_score_7d: null,
    sentiment_trend: null,
    n_articles_7d: null,
  },
  {
    symbol: "BOUNDARY_MEGA",
    sector: "Energy",
    close: 100.0,
    day_change_pct: null,
    market_cap: MEGA_CAP_MIN, // exactly 5 lakh cr -> mega
    pe_ratio: 10,
    signal: "HOLD",
    confidence: 0.3,
    risk_rating: "Medium",
    sentiment_score_7d: 0.1,
    sentiment_trend: "improving",
    n_articles_7d: 1,
  },
  {
    symbol: "BOUNDARY_LARGE",
    sector: "Energy",
    close: 200.0,
    day_change_pct: 0.5,
    market_cap: LARGE_CAP_MIN, // exactly 1 lakh cr -> large
    pe_ratio: 40,
    signal: "SELL",
    confidence: 0.6,
    risk_rating: "High",
    sentiment_score_7d: -0.1,
    sentiment_trend: "deteriorating",
    n_articles_7d: 2,
  },
];

describe("parseFilters & serializeFilters", () => {
  it("omits default values so default URL is empty", () => {
    const params = serializeFilters(DEFAULT_FILTERS);
    expect(params.toString()).toBe("");
    expect(parseFilters(params)).toEqual(DEFAULT_FILTERS);
  });

  it("round-trips full filter state", () => {
    const full: ScreenerFilters = {
      sectors: ["IT", "Metals & Mining"],
      signals: ["BUY", "HOLD"],
      risks: ["LOW", "HIGH"],
      capBuckets: ["mega", "mid"],
      peMin: 12.5,
      peMax: 45,
      sentiment: ["improving", "flat"],
      q: "INF",
      sort: { id: "pe", desc: true },
    };
    const qs = serializeFilters(full);
    expect(parseFilters(qs)).toEqual(full);
  });

  it("round-trips ascending non-default sort", () => {
    const state: ScreenerFilters = {
      ...DEFAULT_FILTERS,
      sectors: ["IT"],
      signals: ["BUY"],
      sort: { id: "pe", desc: false },
    };
    const qs = serializeFilters(state);
    expect(qs.toString()).toBe("sector=IT&signal=BUY&sort=pe");
    expect(parseFilters(qs)).toEqual(state);
  });

  it("accepts repeated params, comma lists, and sort aliases", () => {
    const parsed = parseFilters({
      sector: ["IT", "Energy,FMCG"],
      signal: "buy,sell",
      risk: "low",
      cap: "MEGA,large",
      sentiment: "Improving",
      peMin: "0",
      peMax: "50.5",
      q: "  tcs  ",
      sort: "confidence:desc",
    });
    expect(parsed).toEqual({
      sectors: ["IT", "Energy", "FMCG"],
      signals: ["BUY", "SELL"],
      risks: ["LOW"],
      capBuckets: ["mega", "large"],
      peMin: 0,
      peMax: 50.5,
      sentiment: ["improving"],
      q: "tcs",
      sort: { id: "confidence", desc: true },
    });
  });

  it("drops garbage input and never throws", () => {
    const parsed = parseFilters(
      new URLSearchParams(
        "signal=BANANA&risk=EXTREME&cap=tiny&sentiment=euphoric&peMin=abc&peMax=Infinity&sort=;;;&sector=%3Cscript%3E"
      )
    );
    expect(parsed).toEqual(DEFAULT_FILTERS);
  });

  it("validates sector names against knownSectors when provided", () => {
    const parsed = parseFilters(
      new URLSearchParams("sector=it,FakeSector,Energy"),
      ["IT", "Energy", "FMCG"]
    );
    expect(parsed.sectors).toEqual(["IT", "Energy"]);
  });

  it("handles NaN, empty, and malformed sort values safely", () => {
    expect(parseFilters({ peMin: "NaN", peMax: "", sort: "-unknown" })).toEqual(
      DEFAULT_FILTERS
    );
    expect(parseFilters({ sort: "pe:sideways" }).sort).toEqual({
      id: "symbol",
      desc: false,
    });
  });
});

describe("getCapBucket", () => {
  it("classifies exact rupee thresholds", () => {
    expect(getCapBucket(MEGA_CAP_MIN)).toBe("mega");
    expect(getCapBucket(MEGA_CAP_MIN - 1)).toBe("large");
    expect(getCapBucket(LARGE_CAP_MIN)).toBe("large");
    expect(getCapBucket(LARGE_CAP_MIN - 1)).toBe("mid");
    expect(getCapBucket(0)).toBe("mid");
    expect(getCapBucket(null)).toBeNull();
    expect(getCapBucket(undefined)).toBeNull();
    expect(getCapBucket(Number.NaN)).toBeNull();
  });
});

describe("applyFilters", () => {
  it("filters by sector (case-insensitive)", () => {
    const out = applyFilters(ROWS, { ...DEFAULT_FILTERS, sectors: ["it"] });
    expect(out.map((r) => r.symbol)).toEqual(["INFY", "TCS"]);
  });

  it("filters by signal", () => {
    const out = applyFilters(ROWS, { ...DEFAULT_FILTERS, signals: ["BUY"] });
    expect(out.map((r) => r.symbol)).toEqual(["INFY", "RELIANCE"]);
  });

  it("filters by risk and excludes Unknown", () => {
    const out = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      risks: ["LOW", "MEDIUM"],
    });
    expect(out.map((r) => r.symbol)).toEqual([
      "BOUNDARY_MEGA",
      "INFY",
      "RELIANCE",
      "TCS",
    ]);
  });

  it("filters by cap buckets and excludes null market_cap", () => {
    expect(
      applyFilters(ROWS, { ...DEFAULT_FILTERS, capBuckets: ["mega"] }).map(
        (r) => r.symbol
      )
    ).toEqual(["BOUNDARY_MEGA", "RELIANCE", "TCS"]);
    expect(
      applyFilters(ROWS, { ...DEFAULT_FILTERS, capBuckets: ["large"] }).map(
        (r) => r.symbol
      )
    ).toEqual(["BOUNDARY_LARGE", "INFY"]);
    expect(
      applyFilters(ROWS, { ...DEFAULT_FILTERS, capBuckets: ["mid"] }).map(
        (r) => r.symbol
      )
    ).toEqual(["TRENT"]);
    expect(
      applyFilters(ROWS, {
        ...DEFAULT_FILTERS,
        capBuckets: ["mega", "large", "mid"],
      }).some((r) => r.symbol === "NULLCAP")
    ).toBe(false);
  });

  it("excludes null P/E only when a P/E bound is set", () => {
    expect(
      applyFilters(ROWS, DEFAULT_FILTERS).some((r) => r.symbol === "NULLCAP")
    ).toBe(true);

    const bounded = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      peMin: 20,
      peMax: 40,
    });
    expect(bounded.map((r) => r.symbol)).toEqual([
      "BOUNDARY_LARGE",
      "INFY",
      "RELIANCE",
      "TCS",
    ]);

    const minOnly = applyFilters(ROWS, { ...DEFAULT_FILTERS, peMin: 50 });
    expect(minOnly.map((r) => r.symbol)).toEqual(["TRENT"]);

    const maxOnly = applyFilters(ROWS, { ...DEFAULT_FILTERS, peMax: 10 });
    expect(maxOnly.map((r) => r.symbol)).toEqual(["BOUNDARY_MEGA"]);

    const inverted = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      peMin: 50,
      peMax: 10,
    });
    expect(inverted).toEqual([]);
  });

  it("filters by sentiment trend and excludes nulls", () => {
    const out = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sentiment: ["improving"],
    });
    expect(out.map((r) => r.symbol)).toEqual(["BOUNDARY_MEGA", "RELIANCE"]);
  });

  it("filters by symbol substring query q", () => {
    const out = applyFilters(ROWS, { ...DEFAULT_FILTERS, q: "bound" });
    expect(out.map((r) => r.symbol)).toEqual([
      "BOUNDARY_LARGE",
      "BOUNDARY_MEGA",
    ]);
  });

  it("sorts numbers ascending and descending with nulls always last", () => {
    const asc = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "pe", desc: false },
    });
    expect(asc.at(-1)?.symbol).toBe("NULLCAP");
    expect(asc[0]?.symbol).toBe("BOUNDARY_MEGA");

    const desc = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "pe", desc: true },
    });
    expect(desc.at(-1)?.symbol).toBe("NULLCAP");
    expect(desc[0]?.symbol).toBe("TRENT");
  });

  it("sorts signal and risk by semantic rank with nulls/Unknown last", () => {
    const sigDesc = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "signal", desc: true },
    });
    expect(sigDesc.slice(0, 2).map((r) => r.symbol)).toEqual([
      "INFY",
      "RELIANCE",
    ]);
    expect(sigDesc.at(-1)?.symbol).toBe("NULLCAP");

    const riskAsc = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "risk", desc: false },
    });
    expect(riskAsc.slice(0, 2).map((r) => r.symbol)).toEqual(["INFY", "TCS"]);
    expect(riskAsc.at(-1)?.symbol).toBe("NULLCAP");
  });

  it("sorts sentiment and day_change_pct with nulls last", () => {
    const sentDesc = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "sentiment", desc: true },
    });
    expect(sentDesc[0]?.symbol).toBe("RELIANCE");
    expect(sentDesc.slice(-2).map((r) => r.symbol)).toEqual([
      "NULLCAP",
      "TRENT",
    ]);

    const dayDesc = applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "day_change_pct", desc: true },
    });
    expect(dayDesc[0]?.symbol).toBe("INFY");
    expect(dayDesc.at(-1)?.symbol).toBe("BOUNDARY_MEGA");
  });

  it("does not mutate the input array", () => {
    const copy = [...ROWS];
    applyFilters(ROWS, {
      ...DEFAULT_FILTERS,
      sort: { id: "market_cap", desc: true },
    });
    expect(ROWS).toEqual(copy);
  });
});
