import { describe, expect, it } from "vitest";

import { WS_BACKOFF_MAX_MS, nextDelay } from "@/lib/ws/backoff";

describe("nextDelay", () => {
  it("computes exponential delays from 1 s capped at 30 s with no jitter (random=0.5)", () => {
    const mid = () => 0.5;
    expect(nextDelay(0, mid)).toBe(1_000);
    expect(nextDelay(1, mid)).toBe(2_000);
    expect(nextDelay(2, mid)).toBe(4_000);
    expect(nextDelay(3, mid)).toBe(8_000);
    expect(nextDelay(4, mid)).toBe(16_000);
    expect(nextDelay(5, mid)).toBe(WS_BACKOFF_MAX_MS);
    expect(nextDelay(20, mid)).toBe(WS_BACKOFF_MAX_MS);
  });

  it("applies +/-25% jitter bounds cleanly", () => {
    const low = () => 0;
    const high = () => 1;

    expect(nextDelay(0, low)).toBe(750);
    expect(nextDelay(0, high)).toBe(1_250);

    expect(nextDelay(5, low)).toBe(22_500);
    expect(nextDelay(5, high)).toBe(37_500);
  });

  it("handles negative and non-finite attempts as attempt 0", () => {
    const mid = () => 0.5;
    expect(nextDelay(-3, mid)).toBe(1_000);
    expect(nextDelay(Number.NaN, mid)).toBe(1_000);
  });
});
