import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";

interface WsTicketResponse {
  ticket: string;
  expires_in: number;
}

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

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<WsTicketResponse>("/auth/ws-ticket", {
        method: "POST",
        headers: { Authorization: `Bearer ${accessToken}` },
      })
    );

    if (!data) {
      return NextResponse.json(
        { error: "Unauthorized", code: 401 },
        { status: 401 }
      );
    }

    return NextResponse.json(
      { ticket: data.ticket, expires_in: data.expires_in },
      { status: 200 }
    );
  } catch (err) {
    if (err instanceof ApiError) {
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status }
      );
    }
    return NextResponse.json(
      { error: "Failed to issue WebSocket ticket", code: 500 },
      { status: 500 }
    );
  }
}
