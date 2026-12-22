import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import type { components } from "@/types/api";

type StockOHLCVResponse = components["schemas"]["StockOHLCVResponse"];

const SYMBOL_REGEX = /^[A-Z0-9&-]{1,20}(?:\.NS)?$/;
const DEFAULT_DAYS = 750;
const MIN_DAYS = 1;
const MAX_DAYS = 3650;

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

function parseDays(raw: string | null): number {
  if (!raw) {
    return DEFAULT_DAYS;
  }
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed) || parsed < MIN_DAYS) {
    return DEFAULT_DAYS;
  }
  return Math.min(parsed, MAX_DAYS);
}

export async function GET(
  request: Request,
  { params }: { params: Promise<{ symbol: string }> }
): Promise<NextResponse> {
  const { symbol: rawSymbol } = await params;
  const symbol = parseSymbol(rawSymbol);
  if (!symbol) {
    return NextResponse.json(
      { error: "Invalid stock symbol", code: 400 },
      { status: 400 }
    );
  }

  const url = new URL(request.url);
  const days = parseDays(url.searchParams.get("days"));

  try {
    const data = await apiFetch<StockOHLCVResponse>(
      `/stocks/${encodeURIComponent(symbol)}/ohlcv?days=${days}`,
      { revalidate: 60 }
    );
    return NextResponse.json(data, {
      status: 200,
      headers: {
        "Cache-Control": "public, s-maxage=60, stale-while-revalidate=300",
      },
    });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json(
        { error: error.message, code: error.status },
        { status: error.status }
      );
    }
    return NextResponse.json(
      { error: "Failed to load historical prices", code: 500 },
      { status: 500 }
    );
  }
}
