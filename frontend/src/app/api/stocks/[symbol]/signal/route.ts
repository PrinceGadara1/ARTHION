import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type StockSignalResponse = components["schemas"]["StockSignalResponse"];

const SYMBOL_REGEX = /^[A-Z0-9&-]{1,20}(?:\.NS)?$/;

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

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ symbol: string }> }
): Promise<NextResponse> {
  const { symbol: rawSymbol } = await params;
  const symbol = parseSymbol(rawSymbol);
  if (!symbol) {
    return NextResponse.json(
      { error: "Invalid stock symbol", code: 400 },
      { status: 400, headers: { "Cache-Control": "private, no-store" } }
    );
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<StockSignalResponse>(
        `/stocks/${encodeURIComponent(symbol)}/signal`,
        {
          headers: { Authorization: `Bearer ${accessToken}` },
        }
      )
    );

    if (!data) {
      return NextResponse.json(
        { error: "Unauthorized", code: 401 },
        { status: 401, headers: { "Cache-Control": "private, no-store" } }
      );
    }

    return NextResponse.json(data, {
      status: 200,
      headers: { "Cache-Control": "private, no-store" },
    });
  } catch (err) {
    if (err instanceof ApiError) {
      const headers = new Headers({ "Cache-Control": "private, no-store" });
      if (err.status === 429 && err.retryAfter) {
        headers.set("Retry-After", err.retryAfter);
      }
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers }
      );
    }
    return NextResponse.json(
      { error: "Failed to load trading signal", code: 500 },
      { status: 500, headers: { "Cache-Control": "private, no-store" } }
    );
  }
}
