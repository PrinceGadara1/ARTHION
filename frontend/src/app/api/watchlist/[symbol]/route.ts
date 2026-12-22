import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type WatchlistItemResponse = components["schemas"]["WatchlistItemResponse"];

const SYMBOL_REGEX = /^[A-Z0-9&-]{1,20}(?:\.NS)?$/;
const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

function parseSymbol(raw: string): string | null {
  let decoded: string;
  try {
    decoded = decodeURIComponent(raw);
  } catch {
    return null;
  }
  const candidate = decoded.trim().toUpperCase();
  if (!SYMBOL_REGEX.test(candidate)) {
    return null;
  }
  return candidate.replace(/\.NS$/, "");
}

function checkOriginOrError(request: Request): NextResponse | null {
  try {
    assertSameOrigin(request);
    return null;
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
}

export async function PUT(
  request: Request,
  { params }: { params: Promise<{ symbol: string }> }
): Promise<NextResponse> {
  const originError = checkOriginOrError(request);
  if (originError) {
    return originError;
  }

  const { symbol: rawSymbol } = await params;
  const symbol = parseSymbol(rawSymbol);
  if (!symbol) {
    return NextResponse.json(
      { error: "Invalid stock symbol", code: 400 },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<WatchlistItemResponse>(
        `/watchlist/${encodeURIComponent(symbol)}`,
        {
          method: "PUT",
          headers: { Authorization: `Bearer ${accessToken}` },
        }
      )
    );

    if (!data) {
      return NextResponse.json(
        { error: "Unauthorized", code: 401 },
        { status: 401, headers: NO_STORE_HEADERS }
      );
    }

    return NextResponse.json(data, {
      status: data.added ? 201 : 200,
      headers: NO_STORE_HEADERS,
    });
  } catch (err) {
    if (err instanceof ApiError) {
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers: NO_STORE_HEADERS }
      );
    }
    return NextResponse.json(
      { error: "Failed to add symbol to watchlist", code: 500 },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
}

export async function DELETE(
  request: Request,
  { params }: { params: Promise<{ symbol: string }> }
): Promise<NextResponse> {
  const originError = checkOriginOrError(request);
  if (originError) {
    return originError;
  }

  const { symbol: rawSymbol } = await params;
  const symbol = parseSymbol(rawSymbol);
  if (!symbol) {
    return NextResponse.json(
      { error: "Invalid stock symbol", code: 400 },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  try {
    // Return a non-null sentinel so withAuthRetry's `null` unambiguously means 401.
    const result = await withAuthRetry(async (accessToken) => {
      await apiFetch<void>(`/watchlist/${encodeURIComponent(symbol)}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${accessToken}` },
      });
      return { deleted: true as const };
    });

    if (!result) {
      return NextResponse.json(
        { error: "Unauthorized", code: 401 },
        { status: 401, headers: NO_STORE_HEADERS }
      );
    }

    return new NextResponse(null, { status: 204, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers: NO_STORE_HEADERS }
      );
    }
    return NextResponse.json(
      { error: "Failed to remove symbol from watchlist", code: 500 },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
}
