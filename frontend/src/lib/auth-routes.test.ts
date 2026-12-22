import { describe, expect, it } from "vitest";

import {
  buildLoginRedirectPath,
  isProtectedPath,
} from "@/lib/auth-routes";

describe("isProtectedPath", () => {
  it.each([
    ["/watchlist", true],
    ["/watchlist/alerts", true],
    ["/settings", true],
    ["/settings/profile", true],
    ["/watchlists", false],
    ["/portfolio", false],
    ["/settings-demo", false],
    ["/", false],
    ["/login", false],
    ["/register", false],
  ])("classifies %j as protected=%s", (pathname, expected) => {
    expect(isProtectedPath(pathname)).toBe(expected);
  });
});

describe("buildLoginRedirectPath", () => {
  it("encodes safe paths and preserves query strings", () => {
    expect(buildLoginRedirectPath("/watchlist")).toBe(
      "/login?next=%2Fwatchlist"
    );
    expect(buildLoginRedirectPath("/watchlist", "?tab=signals")).toBe(
      "/login?next=%2Fwatchlist%3Ftab%3Dsignals"
    );
  });

  it("sanitizes unsafe redirect targets via safeNextPath", () => {
    expect(buildLoginRedirectPath("//evil.com")).toBe("/login?next=%2F");
    expect(buildLoginRedirectPath("/\\evil.com")).toBe("/login?next=%2F");
  });
});
