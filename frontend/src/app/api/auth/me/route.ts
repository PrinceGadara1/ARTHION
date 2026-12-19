import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type UserResponse = components["schemas"]["UserResponse"];

export async function GET(): Promise<NextResponse> {
  try {
    const user = await withAuthRetry((accessToken) =>
      apiFetch<UserResponse>("/auth/me", {
        headers: { Authorization: `Bearer ${accessToken}` },
      })
    );
    return NextResponse.json({ user }, { status: 200 });
  } catch (err) {
    if (err instanceof ApiError) {
      if (err.status === 401) {
        return NextResponse.json({ user: null }, { status: 200 });
      }
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status }
      );
    }
    return NextResponse.json(
      { error: "Failed to load user session", code: 500 },
      { status: 500 }
    );
  }
}
