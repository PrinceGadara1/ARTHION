import { describe, expect, it } from "vitest";

import {
  buildLoginRedirectPath,
  isProtectedPath,
} from "@/lib/auth-routes";

describe("isProtectedPath", () => {
  it.each([
    ["/portfolio", true],
    ["/portfolio/holdings", true],
    ["/settings", true],
    ["/settings/profile", true],
    ["/portfolios", false],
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
    expect(buildLoginRedirectPath("/portfolio")).toBe(
      "/login?next=%2Fportfolio"
    );
    expect(buildLoginRedirectPath("/portfolio", "?tab=signals")).toBe(
      "/login?next=%2Fportfolio%3Ftab%3Dsignals"
    );
  });

  it("sanitizes unsafe redirect targets via safeNextPath", () => {
    expect(buildLoginRedirectPath("//evil.com")).toBe("/login?next=%2F");
    expect(buildLoginRedirectPath("/\\evil.com")).toBe("/login?next=%2F");
  });
});
