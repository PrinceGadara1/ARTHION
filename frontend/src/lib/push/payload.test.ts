import { describe, expect, it } from "vitest";

import {
  DEFAULT_PUSH_TAG,
  DEFAULT_PUSH_TITLE,
  DEFAULT_PUSH_URL,
  parsePushPayload,
  safeNotificationUrl,
} from "./payload";

describe("safeNotificationUrl", () => {
  it("allows same-origin relative paths", () => {
    expect(safeNotificationUrl("/stocks/TCS")).toBe("/stocks/TCS");
    expect(safeNotificationUrl("/settings")).toBe("/settings");
    expect(safeNotificationUrl("/stocks/RELIANCE?tab=signal")).toBe(
      "/stocks/RELIANCE?tab=signal"
    );
  });

  it("rejects protocol-relative, external, script, and malformed URLs", () => {
    expect(safeNotificationUrl("//evil.com")).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl("https://evil.com")).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl("javascript:alert(1)")).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl("/\\evil.com")).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl("/stocks/TCS\nLocation: evil")).toBe(
      DEFAULT_PUSH_URL
    );
    expect(safeNotificationUrl("")).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl(null)).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl(undefined)).toBe(DEFAULT_PUSH_URL);
    expect(safeNotificationUrl(42)).toBe(DEFAULT_PUSH_URL);
  });
});

describe("parsePushPayload", () => {
  it("parses a complete JSON payload", () => {
    const raw = JSON.stringify({
      title: "TCS crossed ₹4,200",
      body: "Price alert triggered at ₹4,205.50",
      tag: "alert-12",
      url: "/stocks/TCS",
    });

    expect(parsePushPayload(raw)).toEqual({
      title: "TCS crossed ₹4,200",
      body: "Price alert triggered at ₹4,205.50",
      tag: "alert-12",
      url: "/stocks/TCS",
    });
  });

  it("returns safe defaults on garbage JSON", () => {
    expect(parsePushPayload("{not valid json")).toEqual({
      title: DEFAULT_PUSH_TITLE,
      body: "",
      tag: DEFAULT_PUSH_TAG,
      url: DEFAULT_PUSH_URL,
    });
  });

  it("returns safe defaults for missing fields and non-object JSON", () => {
    expect(parsePushPayload("{}")).toEqual({
      title: DEFAULT_PUSH_TITLE,
      body: "",
      tag: DEFAULT_PUSH_TAG,
      url: DEFAULT_PUSH_URL,
    });
    expect(parsePushPayload("[]")).toEqual({
      title: DEFAULT_PUSH_TITLE,
      body: "",
      tag: DEFAULT_PUSH_TAG,
      url: DEFAULT_PUSH_URL,
    });
    expect(parsePushPayload("null")).toEqual({
      title: DEFAULT_PUSH_TITLE,
      body: "",
      tag: DEFAULT_PUSH_TAG,
      url: DEFAULT_PUSH_URL,
    });
    expect(parsePushPayload({ title: "   ", tag: "", body: 123 })).toEqual({
      title: DEFAULT_PUSH_TITLE,
      body: "",
      tag: DEFAULT_PUSH_TAG,
      url: DEFAULT_PUSH_URL,
    });
  });

  it("sanitizes unsafe notification URLs", () => {
    for (const unsafe of [
      "//evil.com",
      "https://evil.com",
      "javascript:alert(1)",
    ]) {
      const parsed = parsePushPayload(
        JSON.stringify({
          title: "Alert",
          body: "Check stock",
          tag: "a1",
          url: unsafe,
        })
      );
      expect(parsed.url).toBe(DEFAULT_PUSH_URL);
    }
  });
});
