import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { redirectMock } = vi.hoisted(() => ({
  redirectMock: vi.fn((url: string): never => {
    throw new Error(`NEXT_REDIRECT:${url}`);
  }),
}));

vi.mock("server-only", () => ({}));
vi.mock("next/navigation", () => ({ redirect: redirectMock }));
vi.mock("@/lib/cookies", () => ({
  getAuthCookies: vi.fn().mockResolvedValue({ accessToken: null, refreshToken: null }),
  setAuthCookies: vi.fn().mockResolvedValue(undefined),
  clearAuthCookies: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("@/lib/api", () => ({
  ApiError: class ApiError extends Error {
    constructor(public readonly status: number, message: string) {
      super(message);
    }
  },
  apiFetch: vi.fn(),
}));

import { refreshTokens, requireUser } from "@/lib/session";

beforeEach(() => {
  redirectMock.mockClear();
  vi.stubEnv("API_BASE_URL", "http://localhost:8000/api/v1");
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("requireUser", () => {
  it("redirects to /login?next=... when there is no session", async () => {
    await expect(requireUser("/portfolio")).rejects.toThrow(
      "NEXT_REDIRECT:/login?next=%2Fportfolio"
    );
    expect(redirectMock).toHaveBeenCalledWith("/login?next=%2Fportfolio");
  });

  it("sanitizes unsafe next paths before redirecting", async () => {
    await expect(requireUser("//evil.com")).rejects.toThrow(
      "NEXT_REDIRECT:/login?next=%2F"
    );
    expect(redirectMock).toHaveBeenCalledWith("/login?next=%2F");
  });
});

describe("refreshTokens", () => {
  it("returns null on non-2xx responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: "Refresh token revoked", code: 401 }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        })
      )
    );

    await expect(refreshTokens("expired-refresh")).resolves.toBeNull();
  });

  it("returns the rotated token pair on 200", async () => {
    const pair = {
      access_token: "new-access",
      refresh_token: "new-refresh",
      expires_in: 900,
    };
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(pair), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(refreshTokens("valid-refresh")).resolves.toEqual(pair);
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8000/api/v1/auth/refresh",
      expect.objectContaining({
        method: "POST",
        cache: "no-store",
        signal: expect.any(AbortSignal),
        body: JSON.stringify({ refresh_token: "valid-refresh" }),
      })
    );
  });

  it("returns null on timeout (5 s)", async () => {
    vi.useFakeTimers();
    const timeoutController = new AbortController();
    const timeoutSpy = vi
      .spyOn(AbortSignal, "timeout")
      .mockReturnValue(timeoutController.signal);
    const fetchMock = vi.fn((_input: unknown, init?: RequestInit) => {
      const signal = init?.signal;
      return new Promise<Response>((_resolve, reject) => {
        if (!signal) {
          return;
        }
        if (signal.aborted) {
          reject(signal.reason);
          return;
        }
        signal.addEventListener("abort", () => reject(signal.reason), {
          once: true,
        });
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    try {
      const promise = refreshTokens("valid-refresh");
      expect(timeoutSpy).toHaveBeenCalledWith(5_000);
      setTimeout(
        () => timeoutController.abort(new DOMException("Timed out", "TimeoutError")),
        5_000
      );
      await vi.advanceTimersByTimeAsync(5_000);

      await expect(promise).resolves.toBeNull();
    } finally {
      timeoutSpy.mockRestore();
    }
  });
});
