import { describe, expect, it } from "vitest";

import { formatForRoll } from "@/components/motion/format-number";

describe("formatForRoll", () => {
  it("formats finite numbers using en-IN Intl.NumberFormat by default", () => {
    expect(formatForRoll(123456.789)).toBe("1,23,456.79");
  });

  it("applies custom Intl.NumberFormatOptions", () => {
    expect(
      formatForRoll(24512.5, {
        style: "currency",
        currency: "INR",
        maximumFractionDigits: 2,
      })
    ).toContain("24,512.50");
  });

  it("supports a custom formatter function", () => {
    expect(formatForRoll(1.234, (n) => `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`)).toBe(
      "+1.23%"
    );
  });

  it("returns an em dash for non-finite values", () => {
    expect(formatForRoll(Number.NaN)).toBe("—");
    expect(formatForRoll(Number.POSITIVE_INFINITY)).toBe("—");
    expect(formatForRoll(Number.NEGATIVE_INFINITY)).toBe("—");
  });
});
