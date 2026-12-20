import { describe, expect, it } from "vitest";

import {
  formatIstDateTime,
  formatRelativeTime,
  parseTimestamp,
} from "@/lib/relative-time";

describe("formatRelativeTime", () => {
  const now = new Date("2026-12-20T12:00:00Z");

  it("formats past intervals accurately", () => {
    expect(formatRelativeTime("2026-12-20T11:59:30Z", now)).toBe("just now");
    expect(formatRelativeTime("2026-12-20T11:45:00Z", now)).toBe("15m ago");
    expect(formatRelativeTime("2026-12-20T09:00:00Z", now)).toBe("3h ago");
    expect(formatRelativeTime("2026-12-18T12:00:00Z", now)).toBe("2d ago");
    expect(formatRelativeTime("2026-10-15T12:00:00Z", now)).toBe("2mo ago");
    expect(formatRelativeTime("2024-12-10T12:00:00Z", now)).toBe("2y ago");
  });

  it("normalizes naive timestamps as IST (+05:30) consistently", () => {
    // 2026-12-20T14:30:00+05:30 == 2026-12-20T09:00:00Z (3h before now)
    expect(formatRelativeTime("2026-12-20T14:30:00", now)).toBe("3h ago");
    expect(parseTimestamp("2026-12-20T14:30:00")?.toISOString()).toBe(
      "2026-12-20T09:00:00.000Z"
    );
  });

  it("handles slight clock skew and future timestamps", () => {
    expect(formatRelativeTime("2026-12-20T12:00:25Z", now)).toBe("just now");
    expect(formatRelativeTime("2026-12-20T12:10:00Z", now)).toBe("in 10m");
    expect(formatRelativeTime("2026-12-20T15:00:00Z", now)).toBe("in 3h");
  });

  it("returns empty string on invalid, null, or empty inputs", () => {
    expect(formatRelativeTime(null, now)).toBe("");
    expect(formatRelativeTime(undefined, now)).toBe("");
    expect(formatRelativeTime("", now)).toBe("");
    expect(formatRelativeTime("not-a-date", now)).toBe("");
  });

  it("formats full IST tooltip strings", () => {
    const out = formatIstDateTime("2026-12-20T09:00:00Z");
    expect(out).toContain("2026");
    expect(out).toContain("IST");
  });
});
