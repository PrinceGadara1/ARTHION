import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { setAuthCookies } from "@/lib/cookies";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import type { components } from "@/types/api";

type TokenResponse = components["schemas"]["TokenResponse"];
type UserResponse = components["schemas"]["UserResponse"];

function errorResponse(error: string, code: number): NextResponse {
  return NextResponse.json({ error, code }, { status: code });
}

export async function POST(request: Request): Promise<NextResponse> {
  try {
    assertSameOrigin(request);
  } catch (err) {
    if (err instanceof OriginError) {
      return errorResponse(err.message, err.status);
    }
    return errorResponse("Forbidden", 403);
  }

  let payload: unknown;
  try {
    payload = await request.json();
  } catch {
    return errorResponse("Invalid JSON request body", 422);
  }

  if (typeof payload !== "object" || payload === null) {
    return errorResponse("Invalid request body", 422);
  }

  const { email, password } = payload as { email?: unknown; password?: unknown };

  try {
    await apiFetch<UserResponse>("/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });

    const tokens = await apiFetch<TokenResponse>("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });

    const user = await apiFetch<UserResponse>("/auth/me", {
      headers: { Authorization: `Bearer ${tokens.access_token}` },
    });

    await setAuthCookies(tokens);
    return NextResponse.json({ ok: true, user }, { status: 200 });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(err.message, err.status);
    }
    return errorResponse("Registration failed", 500);
  }
}
