import "server-only";

import { redirect } from "next/navigation";

import { ApiError, apiFetch } from "@/lib/api";
import { buildLoginRedirectPath } from "@/lib/auth-routes";
import {
  clearAuthCookies,
  getAuthCookies,
  setAuthCookies,
  type AuthTokenPair,
} from "@/lib/cookies";
import type { components } from "@/types/api";

export type UserResponse = components["schemas"]["UserResponse"];

const REFRESH_TIMEOUT_MS = 5_000;

function isTokenPair(value: unknown): value is AuthTokenPair {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.access_token === "string" &&
    candidate.access_token.length > 0 &&
    typeof candidate.refresh_token === "string" &&
    candidate.refresh_token.length > 0 &&
    typeof candidate.expires_in === "number" &&
    Number.isFinite(candidate.expires_in) &&
    candidate.expires_in > 0
  );
}

/**
 * Exchange a single-use refresh token via plain fetch (no cookies helper).
 * Safe to call from both `src/proxy.ts` and route handlers.
 */
export async function refreshTokens(
  refreshToken: string
): Promise<AuthTokenPair | null> {
  const baseUrl = process.env.API_BASE_URL?.replace(/\/+$/, "");
  if (!baseUrl || !refreshToken) {
    return null;
  }

  try {
    const timeoutSignal = AbortSignal.timeout(REFRESH_TIMEOUT_MS);
    const reqHeaders: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
    };
    const internalKey = process.env.INTERNAL_API_KEY?.trim();
    if (internalKey) {
      reqHeaders["X-Internal-API-Key"] = internalKey;
      try {
        const { headers } = await import("next/headers");
        const headerStore = await headers();
        const forwardedFor = headerStore.get("x-forwarded-for");
        const visitorIp = forwardedFor
          ? forwardedFor
              .split(",")
              .map((entry) => entry.trim())
              .filter(Boolean)
              .at(-1)
          : headerStore.get("x-real-ip")?.trim();
        if (visitorIp) {
          reqHeaders["X-Client-IP"] = visitorIp;
        }
      } catch {
        // Outside a Next.js request context.
      }
    }
    const response = await fetch(`${baseUrl}/auth/refresh`, {
      method: "POST",
      cache: "no-store",
      signal: timeoutSignal,
      headers: reqHeaders,
      body: JSON.stringify({ refresh_token: refreshToken }),
    });

    if (!response.ok) {
      return null;
    }

    const body: unknown = await response.json();
    return isTokenPair(body) ? body : null;
  } catch {
    return null;
  }
}

/**
 * Server Component session reader. NEVER refreshes because Server Components
 * cannot mutate response cookies.
 */
export async function getUser(): Promise<UserResponse | null> {
  const { accessToken } = await getAuthCookies();
  if (!accessToken) {
    return null;
  }

  try {
    return await apiFetch<UserResponse>("/auth/me", {
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    });
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      return null;
    }
    throw err;
  }
}

/**
 * Defence-in-depth guard for protected Server Components and pages.
 */
export async function requireUser(nextPath = "/"): Promise<UserResponse> {
  const user = await getUser();
  if (!user) {
    redirect(buildLoginRedirectPath(nextPath));
  }
  return user;
}

/**
 * Route-handler helper: runs `fn(accessToken)`, performing at most ONE token
 * refresh on missing access cookie or backend 401, then retries once.
 * Returns `null` when no valid session can be established.
 */
export async function withAuthRetry<T>(
  fn: (accessToken: string) => Promise<T>
): Promise<T | null> {
  const { accessToken, refreshToken } = await getAuthCookies();

  if (accessToken) {
    try {
      return await fn(accessToken);
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 401)) {
        throw err;
      }
    }
  }

  if (!refreshToken) {
    return null;
  }

  const tokens = await refreshTokens(refreshToken);
  if (!tokens) {
    await clearAuthCookies();
    return null;
  }

  await setAuthCookies(tokens);

  try {
    return await fn(tokens.access_token);
  } catch (err) {
    if (err instanceof ApiError && err.status === 401) {
      return null;
    }
    throw err;
  }
}
