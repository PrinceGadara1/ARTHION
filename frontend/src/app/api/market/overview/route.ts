import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import type { components } from "@/types/api";

type MarketOverviewResponse = components["schemas"]["MarketOverviewResponse"];

export async function GET() {
  try {
    const data = await apiFetch<MarketOverviewResponse>("/market/overview", {
      revalidate: 30,
    });
    return NextResponse.json(data);
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json(
        { error: error.message, code: error.status },
        { status: error.status }
      );
    }
    return NextResponse.json(
      { error: "Failed to load market overview", code: 500 },
      { status: 500 }
    );
  }
}
