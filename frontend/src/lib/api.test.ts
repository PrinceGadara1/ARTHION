import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));
vi.mock("@/lib/env", () => ({
  env: { API_BASE_URL: "http://localhost:8000/api/v1" },
}));

import { ApiError, apiFetch } from "@/lib/api";

afterEach(() => {
  vi.unstubAllGlobals();
});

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
      expect.objectContaining({ cache: "no-store" })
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
});
