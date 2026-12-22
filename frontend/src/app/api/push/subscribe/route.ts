import { NextResponse } from "next/server";
import { z } from "zod";

import { ApiError, apiFetch } from "@/lib/api";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type PushSubscriptionItem = components["schemas"]["PushSubscriptionItem"];

const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

const subscribeSchema = z.object({
  endpoint: z.string().min(1),
  keys: z.object({
    p256dh: z.string().min(1),
    auth: z.string().min(1),
  }),
});

const deleteSchema = z.object({
  endpoint: z.string().min(1),
});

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

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return errorResponse("Invalid JSON body", 400);
  }

  const parsed = subscribeSchema.safeParse(body);
  if (!parsed.success) {
    return errorResponse("Invalid push subscription payload", 400);
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<PushSubscriptionItem>("/push/subscribe", {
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

    return NextResponse.json(data, { status: 200, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(err.message, err.status, err.retryAfter);
    }
    return errorResponse("Failed to save push subscription", 500);
  }
}

export async function DELETE(request: Request): Promise<NextResponse> {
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

  const parsed = deleteSchema.safeParse(body);
  if (!parsed.success) {
    return errorResponse("Invalid push unsubscribe payload", 400);
  }

  try {
    // Return `true` so a 204 (`undefined`) response is never confused with unauthenticated (`null`).
    const ok = await withAuthRetry(async (accessToken) => {
      await apiFetch<void>("/push/subscribe", {
        method: "DELETE",
        headers: {
          Authorization: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(parsed.data),
      });
      return true;
    });

    if (!ok) {
      return errorResponse("Unauthorized", 401);
    }

    return new NextResponse(null, { status: 204, headers: NO_STORE_HEADERS });
  } catch (err) {
    if (err instanceof ApiError) {
      return errorResponse(err.message, err.status, err.retryAfter);
    }
    return errorResponse("Failed to remove push subscription", 500);
  }
}
