import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type PushTestResponse = components["schemas"]["PushTestResponse"];

const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

function errorResponse(error: string, status: number, retryAfter?: string | null) {
  const headers: Record<string, string> = { ...NO_STORE_HEADERS };
  if (retryAfter) {
    headers["Retry-After"] = retryAfter;
  }
  return NextResponse.json({ error, code: status }, { status, headers });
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

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<PushTestResponse>("/push/test", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${accessToken}`,
        },
      })
    );

    if (!data) {
      return errorResponse("Unauthorized", 401);
    }

    return NextResponse.json(data, { status: 200, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(err.message, err.status, err.retryAfter);
    }
    return errorResponse("Failed to send test notification", 500);
  }
}
