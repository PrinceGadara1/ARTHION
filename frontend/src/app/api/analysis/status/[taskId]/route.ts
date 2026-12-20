import { NextResponse } from "next/server";

import { ApiError, apiFetch } from "@/lib/api";
import { OriginError, assertSameOrigin } from "@/lib/origin";
import { withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type AnalysisTaskStatusResponse =
  components["schemas"]["AnalysisTaskStatusResponse"];

const TASK_ID_REGEX = /^[A-Za-z0-9_-]{8,128}$/;
const NO_STORE_HEADERS = { "Cache-Control": "private, no-store" };

export async function GET(
  request: Request,
  { params }: { params: Promise<{ taskId: string }> }
): Promise<NextResponse> {
  if (request.headers.has("origin")) {
    try {
      assertSameOrigin(request);
    } catch (err) {
      if (err instanceof OriginError) {
        return NextResponse.json(
          { error: err.message, code: err.status },
          { status: err.status, headers: NO_STORE_HEADERS }
        );
      }
      return NextResponse.json(
        { error: "Forbidden", code: 403 },
        { status: 403, headers: NO_STORE_HEADERS }
      );
    }
  }

  const { taskId: rawTaskId } = await params;
  const taskId = rawTaskId.trim();
  if (!TASK_ID_REGEX.test(taskId)) {
    return NextResponse.json(
      { error: "Invalid task id", code: 400 },
      { status: 400, headers: NO_STORE_HEADERS }
    );
  }

  try {
    const data = await withAuthRetry((accessToken) =>
      apiFetch<AnalysisTaskStatusResponse>(
        `/analysis/status/${encodeURIComponent(taskId)}`,
        {
          headers: { Authorization: `Bearer ${accessToken}` },
        }
      )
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
      if (err.status === 403) {
        return NextResponse.json(
          { error: "Premium required", code: 403 },
          { status: 403, headers: NO_STORE_HEADERS }
        );
      }
      const headers = new Headers(NO_STORE_HEADERS);
      if (err.status === 429 && err.retryAfter) {
        headers.set("Retry-After", err.retryAfter);
      }
      return NextResponse.json(
        { error: err.message, code: err.status },
        { status: err.status, headers }
      );
    }
    return NextResponse.json(
      { error: "Failed to load analysis status", code: 500 },
      { status: 500, headers: NO_STORE_HEADERS }
    );
  }
}
