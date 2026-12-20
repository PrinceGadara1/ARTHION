import { describe, expect, it } from "vitest";

import { getSentimentBadge } from "@/lib/sentiment";

describe("getSentimentBadge", () => {
  it("maps known FinBERT labels case-insensitively", () => {
    expect(getSentimentBadge("positive").key).toBe("positive");
    expect(getSentimentBadge("POSITIVE").label).toBe("Positive");
    expect(getSentimentBadge("neutral").key).toBe("neutral");
    expect(getSentimentBadge(" Neutral ").label).toBe("Neutral");
    expect(getSentimentBadge("negative").key).toBe("negative");
    expect(getSentimentBadge("negative").label).toBe("Negative");
  });

  it("falls back to Unscored for missing or unknown labels", () => {
    expect(getSentimentBadge(null)).toMatchObject({
      key: "unscored",
      label: "Unscored",
    });
    expect(getSentimentBadge(undefined)).toMatchObject({
      key: "unscored",
      label: "Unscored",
    });
    expect(getSentimentBadge("")).toMatchObject({
      key: "unscored",
      label: "Unscored",
    });
    expect(getSentimentBadge("bullish")).toMatchObject({
      key: "unscored",
      label: "Unscored",
    });
    expect(getSentimentBadge("mixed_sentiment")).toMatchObject({
      key: "unscored",
      label: "Unscored",
    });
  });
});
