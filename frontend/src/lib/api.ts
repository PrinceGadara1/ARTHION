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

function extractVisitorIp(headerStore: { get(name: string): string | null }): string | null {
  const forwardedFor = headerStore.get("x-forwarded-for");
  if (forwardedFor) {
    // Caddy overwrites/appends the direct peer IP; use the rightmost entry so
    // a client-supplied leading address cannot spoof the rate-limit bucket.
    const parts = forwardedFor
      .split(",")
      .map((entry) => entry.trim())
      .filter(Boolean);
    const last = parts[parts.length - 1];
    if (last) {
      return last;
    }
  }
  const realIp = headerStore.get("x-real-ip")?.trim();
  return realIp || null;
}

/**
 * Build internal forwarding headers (`X-Internal-API-Key` + `X-Client-IP`) so
 * FastAPI can attribute per-visitor rate limits only to trusted Next.js server calls.
 */
export async function getInternalProxyHeaders(): Promise<Record<string, string>> {
  const internalKey = process.env.INTERNAL_API_KEY?.trim();
  if (!internalKey) {
    return {};
  }
  const result: Record<string, string> = {
    "X-Internal-API-Key": internalKey,
  };
  try {
    const { headers } = await import("next/headers");
    const headerStore = await headers();
    const visitorIp = extractVisitorIp(headerStore);
    if (visitorIp) {
      result["X-Client-IP"] = visitorIp;
    }
  } catch {
    // Outside a Next.js request context (e.g. unit tests or static generation).
  }
  return result;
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

  if (process.env.INTERNAL_API_KEY?.trim()) {
    const proxyHeaders = await getInternalProxyHeaders();
    for (const [name, value] of Object.entries(proxyHeaders)) {
      if (!headers.has(name)) {
        headers.set(name, value);
      }
    }
  }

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
