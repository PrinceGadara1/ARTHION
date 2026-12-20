import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type AnalysisGenerateResponse = components["schemas"]["AnalysisGenerateResponse"];

const SYMBOL_REGEX = /^[A-Z0-9&-]{1,20}(?:\.NS)?$/;
const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

function parseSymbol(raw: unknown): string | null {
  if (typeof raw !== "string") {
    return null;
  }
  const candidate = raw.trim().toUpperCase();
  if (!SYMBOL_REGEX.test(candidate)) {
    return null;
  }
  return candidate.replace(/\.NS$/, "");
}

export async function POST(request: Request): Promise<NextResponse> {
  try {
    assertSameOrigin(request);
  } catch (err) {
    if (err instanceof OriginError) {
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers: NO_STORE_HEADERS }
      );
    }
    return NextResponse.json(
      { error: "Forbidden", code: 403 },
      { status: 403, headers: NO_STORE_HEADERS }
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Invalid JSON body", code: 400 },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  const symbol =
    typeof body === "object" && body !== null
      ? parseSymbol((body as Record<string, unknown>).symbol)
      : null;

  if (!symbol) {
    return NextResponse.json(
      { error: "Invalid stock symbol", code: 400 },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<AnalysisGenerateResponse>("/analysis/generate", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ symbol }),
      })
    );

    if (!data) {
      return NextResponse.json(
        { error: "Unauthorized", code: 401 },
        { status: 401, headers: NO_STORE_HEADERS }
      );
    }

    return NextResponse.json(data, { status: 202, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      if (err.status === 403) {
        return NextResponse.json(
          { error: "Premium required", code: 403 },
          { status: 403, headers: NO_STORE_HEADERS }
        );
      }
      const headers = new Headers(NO_STORE_HEADERS);
      if (err.status === 429 && err.retryAfter) {
        headers.set("Retry-After", err.retryAfter);
      }
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers }
      );
    }
    return NextResponse.json(
      { error: "Failed to queue AI analysis", code: 500 },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
}
