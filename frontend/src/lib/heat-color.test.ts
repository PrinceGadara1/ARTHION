import { describe, expect, it } from "vitest";

import { heatColor } from "@/lib/heat-color";

function extractMixPct(color: string): number | null {
  const match = color.match(/(\d+)%/);
  return match ? Number(match[1]) : null;
}

describe("heatColor", () => {
  it("returns neutral token for 0 and non-finite inputs", () => {
    expect(heatColor(0)).toBe("rgb(var(--card))");
    expect(heatColor(-0)).toBe("rgb(var(--card))");
    expect(heatColor(Number.NaN)).toBe("rgb(var(--card))");
    expect(heatColor(Number.POSITIVE_INFINITY)).toBe("rgb(var(--card))");
    expect(heatColor(Number.NEGATIVE_INFINITY)).toBe("rgb(var(--card))");
  });

  it("clamps values outside [-3, +3]", () => {
    expect(heatColor(3)).toBe(heatColor(5));
    expect(heatColor(3)).toBe(heatColor(100));
    expect(heatColor(-3)).toBe(heatColor(-5));
    expect(heatColor(-3)).toBe(heatColor(-100));
  });

  it("uses positive/negative tokens symmetrically", () => {
    for (const mag of [0.5, 1, 1.5, 2.25, 3]) {
      const pos = heatColor(mag);
      const neg = heatColor(-mag);
      expect(pos).toContain("rgb(var(--positive))");
      expect(neg).toContain("rgb(var(--negative))");
      expect(extractMixPct(pos)).toBe(extractMixPct(neg));
    }
    expect(extractMixPct(heatColor(3))!).toBeGreaterThan(
      extractMixPct(heatColor(1))!
    );
  });
});
