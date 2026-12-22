import { NextResponse } from "next/server";
import { z } from "zod";

import { ApiError, apiFetch } from "@/lib/api";
import { mapAlertApiErrorMessage } from "@/lib/alerts/validation";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type AlertItem = components["schemas"]["AlertItem"];

const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };
const ALERT_ID_REGEX = /^[1-9]\d*$/;

const updateAlertSchema = z.object({
  status: z.enum(["active", "cancelled"]),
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

function parseAlertId(raw: string): number | null {
  const trimmed = raw.trim();
  if (!ALERT_ID_REGEX.test(trimmed)) {
    return null;
  }
  const value = Number(trimmed);
  return Number.isSafeInteger(value) && value > 0 ? value : null;
}

function checkOriginOrError(request: Request): NextResponse | null {
  try {
    assertSameOrigin(request);
    return null;
  } catch (err) {
    if (err instanceof OriginError) {
      return errorResponse(err.message, err.status);
    }
    return errorResponse("Forbidden", 403);
  }
}

export async function PATCH(
  request: Request,
  { params }: { params: Promise<{ id: string }> }
): Promise<NextResponse> {
  const originError = checkOriginOrError(request);
  if (originError) {
    return originError;
  }

  const { id: rawId } = await params;
  const alertId = parseAlertId(rawId);
  if (alertId === null) {
    return errorResponse("Invalid alert ID", 400);
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return errorResponse("Invalid JSON body", 400);
  }

  const parsed = updateAlertSchema.safeParse(body);
  if (!parsed.success) {
    return errorResponse("Invalid alert status update", 422);
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<AlertItem>(`/alerts/${alertId}`, {
        method: "PATCH",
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

    return NextResponse.json(data, { status: 200, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(
        mapAlertApiErrorMessage(err.status, err.message, err.retryAfter),
        err.status,
        err.retryAfter
      );
    }
    return errorResponse("Failed to update alert", 500);
  }
}

export async function DELETE(
  request: Request,
  { params }: { params: Promise<{ id: string }> }
): Promise<NextResponse> {
  const originError = checkOriginOrError(request);
  if (originError) {
    return originError;
  }

  const { id: rawId } = await params;
  const alertId = parseAlertId(rawId);
  if (alertId === null) {
    return errorResponse("Invalid alert ID", 400);
  }

  try {
    // Return a non-null sentinel so a 204 (`undefined`) response is never confused with 401.
    const result = await withAuthRetry(async (accessToken) => {
      await apiFetch<void>(`/alerts/${alertId}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${accessToken}` },
      });
      return { deleted: true as const };
    });

    if (!result) {
      return errorResponse("Unauthorized", 401);
    }

    return new NextResponse(null, { status: 204, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(
        mapAlertApiErrorMessage(err.status, err.message, err.retryAfter),
        err.status,
        err.retryAfter
      );
    }
    return errorResponse("Failed to delete alert", 500);
  }
}
