import { describe, expect, it } from "vitest";

import { formatFeatureLabel, prettifyFeatureName } from "@/lib/feature-labels";

describe("feature labels & prettifier", () => {
  it("returns mapped human-readable labels for known features", () => {
    expect(formatFeatureLabel("rsi_14")).toBe("RSI (14)");
    expect(formatFeatureLabel("spx_ret_1d")).toBe("S&P 500 Return (1d)");
    expect(formatFeatureLabel("finbert_score")).toBe("News Sentiment (FinBERT)");
  });

  it("prettifies unknown snake_case names and acronyms", () => {
    expect(formatFeatureLabel("custom_momentum_score")).toBe(
      "Custom Momentum Score"
    );
    expect(prettifyFeatureName("my_rsi_spread_5d")).toBe("My RSI Spread 5d");
    expect(prettifyFeatureName("__leading_trailing__")).toBe(
      "Leading Trailing"
    );
  });

  it("handles empty or prototype-key strings safely", () => {
    expect(formatFeatureLabel("")).toBe("Unknown Feature");
    expect(formatFeatureLabel("   ")).toBe("Unknown Feature");
    expect(formatFeatureLabel("toString")).toBe("Tostring");
    expect(formatFeatureLabel("constructor")).toBe("Constructor");
  });
});
