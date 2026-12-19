import { describe, expect, it } from "vitest";

import { formatPct, formatPrice, formatSignedPoints } from "@/lib/format";

describe("formatPrice", () => {
  it("formats en-IN grouping with 2 decimal places", () => {
    expect(formatPrice(1234567.5)).toBe("12,34,567.50");
    expect(formatPrice(0)).toBe("0.00");
    expect(formatPrice(24500.2)).toBe("24,500.20");
  });

  it("returns em dash for null, undefined, or non-finite values", () => {
    expect(formatPrice(null)).toBe("—");
    expect(formatPrice(undefined)).toBe("—");
    expect(formatPrice(Number.NaN)).toBe("—");
  });
});

describe("formatPct", () => {
  it("adds explicit +/- signs for non-zero values and avoids -0.00%", () => {
    expect(formatPct(1.5)).toBe("+1.50%");
    expect(formatPct(-2.345)).toBe("-2.35%");
    expect(formatPct(0)).toBe("0.00%");
    expect(formatPct(-0.0001)).toBe("0.00%");
    expect(formatPct(null)).toBe("—");
  });
});

describe("formatSignedPoints", () => {
  it("formats signed point changes in en-IN grouping", () => {
    expect(formatSignedPoints(120.5)).toBe("+120.50");
    expect(formatSignedPoints(-1234.5)).toBe("-1,234.50");
    expect(formatSignedPoints(0)).toBe("0.00");
    expect(formatSignedPoints(undefined)).toBe("—");
  });
});
