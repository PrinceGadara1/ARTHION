import { describe, expect, it } from "vitest";

import { safeNextPath } from "@/lib/safe-next";

describe("safeNextPath", () => {
  it.each([
    ["/watchlist", "/watchlist"],
    ["//evil.com", "/"],
    ["https://evil.com", "/"],
    ["/\\evil.com", "/"],
    ["", "/"],
    [null, "/"],
  ])("maps %j to %j", (input, expected) => {
    expect(safeNextPath(input)).toBe(expected);
  });
});
