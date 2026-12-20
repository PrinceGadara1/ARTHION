import { describe, expect, it } from "vitest";

import {
  formatCrore,
  formatFraction,
  formatPct,
  formatPrice,
  formatRatio,
  formatSignedPoints,
} from "@/lib/format";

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

describe("formatCrore", () => {
  it("formats rupees using the Indian crore and lakh crore system", () => {
    expect(formatCrore(12.4e12)).toBe("Rs 12.4 lakh cr");
    expect(formatCrore(16861543530496)).toBe("Rs 16.9 lakh cr");
    expect(formatCrore(85_000 * 1e7)).toBe("Rs 85,000 cr");
    expect(formatCrore(1_234 * 1e7)).toBe("Rs 1,234 cr");
    expect(formatCrore(5_000_000)).toBe("Rs 0.50 cr");
    expect(formatCrore(0)).toBe("Rs 0 cr");
  });

  it("handles negative, huge, and missing values", () => {
    expect(formatCrore(-85_000 * 1e7)).toBe("-Rs 85,000 cr");
    expect(formatCrore(-12.4e12)).toBe("-Rs 12.4 lakh cr");
    expect(formatCrore(1.5e15)).toBe("Rs 1,500.0 lakh cr");
    expect(formatCrore(null)).toBe("N/A");
    expect(formatCrore(undefined)).toBe("N/A");
    expect(formatCrore(Number.NaN)).toBe("N/A");
  });
});

describe("formatRatio", () => {
  it("formats ratios to 2 decimal places with N/A for missing values", () => {
    expect(formatRatio(20.5002)).toBe("20.50");
    expect(formatRatio(1.7853)).toBe("1.79");
    expect(formatRatio(-4.2)).toBe("-4.20");
    expect(formatRatio(-0.0001)).toBe("0.00");
    expect(formatRatio(12345.6)).toBe("12,345.60");
    expect(formatRatio(null)).toBe("N/A");
    expect(formatRatio(undefined)).toBe("N/A");
    expect(formatRatio(Number.POSITIVE_INFINITY)).toBe("N/A");
  });
});

describe("formatFraction", () => {
  it("converts fractional values (0.12 = 12%) to signed percentages", () => {
    expect(formatFraction(0.12)).toBe("+12.00%");
    expect(formatFraction(0.298)).toBe("+29.80%");
    expect(formatFraction(-0.0525)).toBe("-5.25%");
    expect(formatFraction(0)).toBe("0.00%");
    expect(formatFraction(-0.00001)).toBe("0.00%");
    expect(formatFraction(12.345)).toBe("+1234.50%");
    expect(formatFraction(null)).toBe("N/A");
    expect(formatFraction(undefined)).toBe("N/A");
    expect(formatFraction(Number.NaN)).toBe("N/A");
  });
});
