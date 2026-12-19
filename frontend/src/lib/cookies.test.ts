import { describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));
vi.mock("next/headers", () => ({ cookies: vi.fn() }));

import {
  ACCESS_COOKIE,
  REFRESH_COOKIE,
  REFRESH_MAX_AGE_SECONDS,
  buildAuthCookieOptions,
} from "@/lib/cookies";

describe("buildAuthCookieOptions", () => {
  it("uses secure=false outside production and sets required flags", () => {
    expect(ACCESS_COOKIE).toBe("sx_access");
    expect(REFRESH_COOKIE).toBe("sx_refresh");
    expect(buildAuthCookieOptions(900, "development")).toEqual({
      httpOnly: true,
      sameSite: "lax",
      path: "/",
      secure: false,
      maxAge: 900,
    });
    expect(buildAuthCookieOptions(900, "test").secure).toBe(false);
  });

  it("uses secure=true when NODE_ENV is production", () => {
    expect(buildAuthCookieOptions(REFRESH_MAX_AGE_SECONDS, "production")).toEqual({
      httpOnly: true,
      sameSite: "lax",
      path: "/",
      secure: true,
      maxAge: 7 * 24 * 60 * 60,
    });
  });
});
