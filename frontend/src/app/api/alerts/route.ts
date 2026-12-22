import { NextResponse } from "next/server";
import { z } from "zod";

import { ApiError, apiFetch } from "@/lib/api";
import { mapAlertApiErrorMessage } from "@/lib/alerts/validation";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type AlertItem = components["schemas"]["AlertItem"];
type AlertsListResponse = components["schemas"]["AlertsListResponse"];

const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

const createAlertSchema = z.object({
  symbol: z.string().trim().min(1).max(24),
  direction: z.enum(["above", "below"]),
  target_price: z.number().finite().positive(),
});

function errorResponse(
  error: string,
  status: number,
  retryAfter?: string | null
) {
  const headers: Record<string, string> = { ...NO_STORE_HEADERS };
  if (retryAfter) {
    headers["Retry-After"] = retryAfter;
  }
  return NextResponse.json({ error, code: status }, { status, headers });
}

export async function GET(): Promise<NextResponse> {
  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<AlertsListResponse>("/alerts", {
        headers: { Authorization: `Bearer ${accessToken}` },
      })
    );

    if (!data) {
      return errorResponse("Unauthorized", 401);
    }

    return NextResponse.json(data, { status: 200, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(
        mapAlertApiErrorMessage(err.status, err.message, err.retryAfter),
        err.status,
        err.retryAfter
      );
    }
    return errorResponse("Failed to load alerts", 500);
  }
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

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return errorResponse("Invalid JSON body", 400);
  }

  const parsed = createAlertSchema.safeParse(body);
  if (!parsed.success) {
    return errorResponse("Invalid alert request payload", 422);
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<AlertItem>("/alerts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(parsed.data),
      })
    );

    if (!data) {
      return errorResponse("Unauthorized", 401);
    }

    return NextResponse.json(data, { status: 201, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(
        mapAlertApiErrorMessage(err.status, err.message, err.retryAfter),
        err.status,
        err.retryAfter
      );
    }
    return errorResponse("Failed to create alert", 500);
  }
}
