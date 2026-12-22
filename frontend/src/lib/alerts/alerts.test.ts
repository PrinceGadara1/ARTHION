import { describe, expect, it } from "vitest";

import {
  addAlertToCache,
  removeAlertFromCache,
  updateAlertStatusInCache,
  type AlertItem,
  type AlertsListResponse,
} from "@/lib/alerts/cache";
import { formatAlertTimestampIST, getAlertStatusChip } from "@/lib/alerts/status";
import {
  getAlertPriceBounds,
  mapAlertApiErrorMessage,
  validateAlertPrice,
} from "@/lib/alerts/validation";

const SEED_ALERTS: AlertsListResponse = {
  count: 2,
  active_count: 1,
  limit: 3,
  items: [
    {
      id: 1,
      symbol: "TCS",
      direction: "above",
      target_price: 4200,
      status: "active",
      created_at: "2026-12-21T04:30:00Z",
    },
    {
      id: 2,
      symbol: "RELIANCE",
      direction: "below",
      target_price: 1200,
      status: "triggered",
      created_at: "2026-12-20T04:30:00Z",
      triggered_at: "2026-12-20T09:00:00Z",
      triggered_price: 1198.5,
    },
  ],
};

describe("validateAlertPrice", () => {
  it("computes 0.2x and 5x bounds", () => {
    expect(getAlertPriceBounds(1000)).toEqual({ min: 200, max: 5000 });
    expect(getAlertPriceBounds(0)).toBeNull();
    expect(getAlertPriceBounds(Number.NaN)).toBeNull();
  });

  it("accepts exact 0.2x and 5x boundaries and in-range prices", () => {
    expect(validateAlertPrice("200", 1000)).toEqual({ ok: true, value: 200 });
    expect(validateAlertPrice("5000", 1000)).toEqual({ ok: true, value: 5000 });
    expect(validateAlertPrice(" 1250.5 ", 1000)).toEqual({
      ok: true,
      value: 1250.5,
    });
  });

  it("rejects out-of-range, NaN, negative, zero, and empty inputs", () => {
    expect(validateAlertPrice("199.99", 1000).ok).toBe(false);
    expect(validateAlertPrice("5000.01", 1000).ok).toBe(false);
    expect(validateAlertPrice("100000", 1000).ok).toBe(false);
    expect(validateAlertPrice("NaN", 1000).ok).toBe(false);
    expect(validateAlertPrice("Infinity", 1000).ok).toBe(false);
    expect(validateAlertPrice("-10", 1000).ok).toBe(false);
    expect(validateAlertPrice("0", 1000).ok).toBe(false);
    expect(validateAlertPrice("", 1000).ok).toBe(false);
    expect(validateAlertPrice("   ", 1000).ok).toBe(false);
    expect(validateAlertPrice("123abc", 1000).ok).toBe(false);
  });

  it("rejects when lastClose is missing or invalid", () => {
    expect(validateAlertPrice("100", null).ok).toBe(false);
    expect(validateAlertPrice("100", -5).ok).toBe(false);
  });
});

describe("mapAlertApiErrorMessage", () => {
  it("maps 403 limit, 422 range, and 429 retry-after", () => {
    expect(mapAlertApiErrorMessage(403, "Alert limit reached")).toMatch(
      /Alert limit reached/i
    );
    expect(
      mapAlertApiErrorMessage(422, "target_price outside 0.2x to 5x range")
    ).toMatch(/0\.2× and 5×/);
    expect(mapAlertApiErrorMessage(429, "Rate limit exceeded", "42")).toContain(
      "42s"
    );
  });
});

describe("alert cache helpers", () => {
  it("adds a new alert immutably and replaces matching ids", () => {
    const created: AlertItem = {
      id: 3,
      symbol: "INFY",
      direction: "above",
      target_price: 1900,
      status: "active",
    };

    const next = addAlertToCache(SEED_ALERTS, created);
    expect(next.count).toBe(3);
    expect(next.active_count).toBe(2);
    expect(next.items.map((item) => item.id)).toEqual([3, 1, 2]);
    expect(SEED_ALERTS.count).toBe(2);

    const updated = addAlertToCache(next, { ...created, status: "cancelled" });
    expect(updated.count).toBe(3);
    expect(updated.active_count).toBe(1);
    expect(updated.items[0].status).toBe("cancelled");

    const fromEmpty = addAlertToCache(undefined, created);
    expect(fromEmpty.count).toBe(1);
    expect(fromEmpty.active_count).toBe(1);
    expect(fromEmpty.limit).toBe(3);
  });

  it("updates alert status immutably and clears trigger metadata when re-armed", () => {
    const cancelled = updateAlertStatusInCache(SEED_ALERTS, 1, "cancelled");
    expect(cancelled?.active_count).toBe(0);
    expect(cancelled?.items[0].status).toBe("cancelled");
    expect(SEED_ALERTS.items[0].status).toBe("active");

    const rearmed = updateAlertStatusInCache(SEED_ALERTS, 2, "active");
    expect(rearmed?.active_count).toBe(2);
    expect(rearmed?.items[1].status).toBe("active");
    expect(rearmed?.items[1].triggered_at).toBeNull();
    expect(rearmed?.items[1].triggered_price).toBeNull();

    expect(updateAlertStatusInCache(undefined, 1, "cancelled")).toBeUndefined();
    expect(updateAlertStatusInCache(SEED_ALERTS, 999, "cancelled")).toBe(
      SEED_ALERTS
    );
  });

  it("removes an alert immutably and updates counts", () => {
    const removed = removeAlertFromCache(SEED_ALERTS, 1);
    expect(removed?.count).toBe(1);
    expect(removed?.active_count).toBe(0);
    expect(removed?.items.map((item) => item.id)).toEqual([2]);
    expect(SEED_ALERTS.count).toBe(2);

    expect(removeAlertFromCache(SEED_ALERTS, 999)).toBe(SEED_ALERTS);
    expect(removeAlertFromCache(undefined, 1)).toBeUndefined();
  });
});

describe("alert status chip mapper", () => {
  it("maps active, triggered, cancelled, and unknown statuses", () => {
    expect(getAlertStatusChip("active").label).toBe("Active");
    expect(getAlertStatusChip("triggered").label).toBe("Triggered");
    expect(getAlertStatusChip("cancelled").label).toBe("Cancelled");
    expect(getAlertStatusChip("unexpected").label).toBe("Unknown");
  });

  it("formats timestamps in IST", () => {
    const formatted = formatAlertTimestampIST("2026-12-20T09:00:00Z");
    expect(formatted).toContain("IST");
    expect(formatted).toMatch(/02:30/i);
    expect(formatAlertTimestampIST(null)).toBeNull();
    expect(formatAlertTimestampIST("not-a-date")).toBeNull();
  });
});
