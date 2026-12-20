import { afterEach, describe, expect, it, vi } from "vitest";

const { getAuthCookiesMock, clearAuthCookiesMock } = vi.hoisted(() => ({
  getAuthCookiesMock: vi.fn().mockResolvedValue({
    accessToken: null,
    refreshToken: null,
  }),
  clearAuthCookiesMock: vi.fn().mockResolvedValue(undefined),
}));

vi.mock("server-only", () => ({}));
vi.mock("next/navigation", () => ({ redirect: vi.fn() }));
vi.mock("@/lib/env", () => ({
  env: { API_BASE_URL: "http://localhost:8000/api/v1" },
}));
vi.mock("@/lib/cookies", () => ({
  getAuthCookies: getAuthCookiesMock,
  setAuthCookies: vi.fn().mockResolvedValue(undefined),
  clearAuthCookies: clearAuthCookiesMock,
}));

import { POST as logoutPost } from "@/app/api/auth/logout/route";
import { ApiError, apiFetch } from "@/lib/api";

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  getAuthCookiesMock.mockReset();
  clearAuthCookiesMock.mockReset();
});

function mockHangingFetch(): ReturnType<typeof vi.fn> {
  return vi.fn((_input: unknown, init?: RequestInit) => {
    const signal = init?.signal;
    return new Promise<Response>((_resolve, reject) => {
      if (!signal) {
        return;
      }
      if (signal.aborted) {
        reject(signal.reason);
        return;
      }
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    });
  });
}

describe("apiFetch ApiError mapping", () => {
  it("maps backend {error, code} JSON body on non-2xx responses to ApiError", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ error: "Stock INVALID not found", code: 404 }), {
        status: 404,
        statusText: "Not Found",
        headers: { "Content-Type": "application/json" },
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(apiFetch("/stocks/INVALID")).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      message: "Stock INVALID not found",
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8000/api/v1/stocks/INVALID",
      expect.objectContaining({
        cache: "no-store",
        signal: expect.any(AbortSignal),
      })
    );
  });

  it("maps network failures to ApiError(503, 'API unreachable')", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));

    let caught: unknown;
    try {
      await apiFetch("/health");
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(ApiError);
    expect(caught).toMatchObject({
      status: 503,
      message: "API unreachable",
    });
  });

  it("times out and throws ApiError(504, 'API timed out')", async () => {
    vi.useFakeTimers();
    const timeoutController = new AbortController();
    const timeoutSpy = vi
      .spyOn(AbortSignal, "timeout")
      .mockReturnValue(timeoutController.signal);
    const fetchMock = mockHangingFetch();
    vi.stubGlobal("fetch", fetchMock);

    const request = apiFetch("/health", { timeoutMs: 250 });
    const assertion = expect(request).rejects.toMatchObject({
      name: "ApiError",
      status: 504,
      message: "API timed out",
    });

    expect(timeoutSpy).toHaveBeenCalledWith(250);
    setTimeout(
      () => timeoutController.abort(new DOMException("Timed out", "TimeoutError")),
      250
    );
    await vi.advanceTimersByTimeAsync(250);
    await assertion;
  });

  it("combines caller signal and timeout signal via AbortSignal.any", async () => {
    const callerController = new AbortController();
    const anySpy = vi.spyOn(AbortSignal, "any");
    const fetchMock = mockHangingFetch();
    vi.stubGlobal("fetch", fetchMock);

    const request = apiFetch("/health", {
      signal: callerController.signal,
      timeoutMs: 5_000,
    });
    const assertion = expect(request).rejects.toMatchObject({
      name: "ApiError",
      status: 503,
      message: "API unreachable",
    });

    expect(anySpy).toHaveBeenCalledOnce();
    callerController.abort(new DOMException("Cancelled", "AbortError"));
    await assertion;
  });
});

describe("POST /api/auth/logout with only refresh cookie", () => {
  it("calls /auth/refresh then /auth/logout with rotated tokens and clears cookies", async () => {
    vi.stubEnv("API_BASE_URL", "http://localhost:8000/api/v1");
    getAuthCookiesMock.mockResolvedValue({
      accessToken: null,
      refreshToken: "old-refresh",
    });

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            access_token: "new-access",
            refresh_token: "new-refresh",
            expires_in: 900,
          }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }
        )
      )
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetchMock);

    const req = new Request("http://localhost:3000/api/auth/logout", {
      method: "POST",
      headers: {
        origin: "http://localhost:3000",
        host: "localhost:3000",
      },
    });
    const res = await logoutPost(req);

    expect(res.status).toBe(204);
    expect(clearAuthCookiesMock).toHaveBeenCalledOnce();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    const [refreshUrl, refreshInit] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(refreshUrl).toBe("http://localhost:8000/api/v1/auth/refresh");
    expect(refreshInit.method).toBe("POST");
    expect(JSON.parse(String(refreshInit.body))).toEqual({
      refresh_token: "old-refresh",
    });

    const [logoutUrl, logoutInit] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(logoutUrl).toBe("http://localhost:8000/api/v1/auth/logout");
    expect(logoutInit.method).toBe("POST");
    expect(new Headers(logoutInit.headers).get("Authorization")).toBe(
      "Bearer new-access"
    );
    expect(JSON.parse(String(logoutInit.body))).toEqual({
      refresh_token: "new-refresh",
    });
  });
});
