import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type WatchlistQuotesResponse = components["schemas"]["WatchlistQuotesResponse"];

const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

export async function GET(): Promise<NextResponse> {
  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<WatchlistQuotesResponse>("/watchlist/quotes", {
        headers: { Authorization: `Bearer ${accessToken}` },
      })
    );

    if (!data) {
      return NextResponse.json(
        { error: "Unauthorized", code: 401 },
        { status: 401, headers: NO_STORE_HEADERS }
      );
    }

    return NextResponse.json(data, { status: 200, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers: NO_STORE_HEADERS }
      );
    }
    return NextResponse.json(
      { error: "Failed to load watchlist", code: 500 },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
}
