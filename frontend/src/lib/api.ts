import "server-only";

import { env } from "@/lib/env";

export class ApiError extends Error {
  public readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

interface BackendErrorBody {
  error?: unknown;
  code?: unknown;
}

function buildUrl(path: string): string {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${env.API_BASE_URL}${normalizedPath}`;
}

export async function apiFetch<T>(
  path: string,
  init: RequestInit = {}
): Promise<T> {
  const headers = new Headers(init.headers);
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(buildUrl(path), {
      cache: "no-store",
      ...init,
      headers,
    });
  } catch {
    throw new ApiError(503, "API unreachable");
  }

  if (!response.ok) {
    let status = response.status;
    let message = response.statusText || `Request failed with status ${response.status}`;

    try {
      const body = (await response.json()) as BackendErrorBody;
      if (typeof body?.error === "string" && body.error.trim().length > 0) {
        message = body.error;
      }
      if (typeof body?.code === "number" && Number.isFinite(body.code)) {
        status = body.code;
      }
    } catch {
      // Non-JSON error body: keep HTTP status and statusText fallback.
    }

    throw new ApiError(status, message);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(502, "Invalid JSON response from API");
  }
}
