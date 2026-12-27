import "server-only";

import { env } from "@/lib/env";

export class ApiError extends Error {
  public readonly status: number;
  public readonly retryAfter: string | null;

  constructor(status: number, message: string, retryAfter: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

const DEFAULT_TIMEOUT_MS = 10_000;

function isTimeoutError(err: unknown, timeoutSignal: AbortSignal): boolean {
  if (timeoutSignal.aborted) {
    return true;
  }
  return (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err as { name?: unknown }).name === "TimeoutError"
  );
}

interface BackendErrorBody {
  error?: unknown;
  code?: unknown;
}

function buildUrl(path: string): string {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${env.API_BASE_URL}${normalizedPath}`;
}

export interface ApiFetchOptions extends RequestInit {
  /**
   * Optional Next.js Data Cache revalidation window in seconds.
   * Leave unset (default) for `cache: "no-store"`.
   * NEVER set on requests that read cookies or user-specific data.
   */
  revalidate?: number;
  /**
   * Per-request timeout in milliseconds (defaults to 10_000).
   */
  timeoutMs?: number;
}

export async function apiFetch<T>(
  path: string,
  init: ApiFetchOptions = {}
): Promise<T> {
  const {
    revalidate,
    next,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal: callerSignal,
    ...restInit
  } = init;
  const headers = new Headers(restInit.headers);
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }

  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  const signal = callerSignal
    ? AbortSignal.any([callerSignal, timeoutSignal])
    : timeoutSignal;

  const fetchInit: RequestInit =
    revalidate !== undefined
      ? {
          ...restInit,
          headers,
          signal,
          next: { ...next, revalidate },
        }
      : {
          cache: "no-store",
          ...restInit,
          headers,
          signal,
          ...(next !== undefined ? { next } : {}),
        };

  let response: Response;
  try {
    response = await fetch(buildUrl(path), fetchInit);
  } catch (err) {
    if (isTimeoutError(err, timeoutSignal)) {
      throw new ApiError(504, "API timed out");
    }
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

    const retryAfter = response.headers.get("retry-after");
    throw new ApiError(status, message, retryAfter);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  try {
    return (await response.json()) as T;
  } catch (err) {
    if (isTimeoutError(err, timeoutSignal)) {
      throw new ApiError(504, "API timed out");
    }
    throw new ApiError(502, "Invalid JSON response from API");
  }
}
