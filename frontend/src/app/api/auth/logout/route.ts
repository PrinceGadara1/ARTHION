import { NextResponse } from "next/server";

import { apiFetch } from "@/lib/api";
import { clearAuthCookies, getAuthCookies } from "@/lib/cookies";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { refreshTokens } from "@/lib/session";

export async function POST(request: Request): Promise<NextResponse> {
  try {
    assertSameOrigin(request);
  } catch (err) {
    if (err instanceof OriginError) {
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status }
      );
    }
    return NextResponse.json({ error: "Forbidden", code: 403 }, { status: 403 });
  }

  const { accessToken, refreshToken } = await getAuthCookies();

  try {
    let tokenToRevoke = accessToken;
    let refreshToRevoke = refreshToken;

    if (!tokenToRevoke && refreshToRevoke) {
      const refreshed = await refreshTokens(refreshToRevoke);
      if (refreshed) {
        tokenToRevoke = refreshed.access_token;
        refreshToRevoke = refreshed.refresh_token;
      }
    }

    if (tokenToRevoke) {
      await apiFetch<void>("/auth/logout", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${tokenToRevoke}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(
          refreshToRevoke ? { refresh_token: refreshToRevoke } : {}
        ),
      });
    }
  } catch {
    // Always clear local cookies even if backend revocation fails.
  } finally {
    await clearAuthCookies();
  }

  return new NextResponse(null, { status: 204 });
}
