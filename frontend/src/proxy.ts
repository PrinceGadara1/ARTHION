import { NextRequest, NextResponse } from "next/server";

import {
  buildLoginRedirectPath,
  isAuthPath,
  isProtectedPath,
} from "@/lib/auth-routes";
import {
  ACCESS_COOKIE,
  REFRESH_COOKIE,
  REFRESH_MAX_AGE_SECONDS,
  buildAuthCookieOptions,
  type AuthTokenPair,
} from "@/lib/cookies";
import { refreshTokens } from "@/lib/session";

function isPrefetchRequest(request: NextRequest): boolean {
  return (
    request.headers.get("next-router-prefetch") !== null ||
    request.headers.get("purpose") === "prefetch"
  );
}

function buildUpdatedCookieHeader(
  request: NextRequest,
  tokens: AuthTokenPair
): string {
  const cookieMap = new Map<string, string>();
  for (const cookie of request.cookies.getAll()) {
    cookieMap.set(cookie.name, cookie.value);
  }
  cookieMap.set(ACCESS_COOKIE, tokens.access_token);
  cookieMap.set(REFRESH_COOKIE, tokens.refresh_token);
  return Array.from(cookieMap.entries())
    .map(([name, value]) => `${name}=${value}`)
    .join("; ");
}

function applyRefreshedCookies(
  response: NextResponse,
  tokens: AuthTokenPair
): void {
  response.cookies.set(
    ACCESS_COOKIE,
    tokens.access_token,
    buildAuthCookieOptions(tokens.expires_in)
  );
  response.cookies.set(
    REFRESH_COOKIE,
    tokens.refresh_token,
    buildAuthCookieOptions(REFRESH_MAX_AGE_SECONDS)
  );
}

function applyClearedCookies(response: NextResponse): void {
  response.cookies.set(ACCESS_COOKIE, "", buildAuthCookieOptions(0));
  response.cookies.set(REFRESH_COOKIE, "", buildAuthCookieOptions(0));
}

export async function proxy(request: NextRequest): Promise<NextResponse> {
  // 1. Skip prefetches so single-use refresh tokens aren't raced across parallel links.
  if (isPrefetchRequest(request)) {
    return NextResponse.next();
  }

  let accessToken = request.cookies.get(ACCESS_COOKIE)?.value ?? null;
  const refreshToken = request.cookies.get(REFRESH_COOKIE)?.value ?? null;
  let refreshedTokens: AuthTokenPair | null = null;
  let shouldClearCookies = false;

  // 2. Access cookie expired/missing while refresh cookie exists -> one silent refresh.
  if (!accessToken && refreshToken) {
    const tokens = await refreshTokens(refreshToken);
    if (tokens) {
      refreshedTokens = tokens;
      accessToken = tokens.access_token;
    } else {
      shouldClearCookies = true;
    }
  }

  const hasSession = Boolean(accessToken);
  const { pathname, search } = request.nextUrl;

  // 3. Protected pages redirect unauthenticated users to /login?next=...
  if (isProtectedPath(pathname) && !hasSession) {
    const redirectUrl = new URL(
      buildLoginRedirectPath(pathname, search),
      request.url
    );
    const response = NextResponse.redirect(redirectUrl);
    if (shouldClearCookies) {
      applyClearedCookies(response);
    }
    return response;
  }

  // 4. Logged-in users visiting /login or /register bounce to "/".
  if (isAuthPath(pathname) && hasSession) {
    const response = NextResponse.redirect(new URL("/", request.url));
    if (refreshedTokens) {
      applyRefreshedCookies(response, refreshedTokens);
    }
    return response;
  }

  // Forward the fresh access/refresh cookies to the downstream Server Component
  // so the first render after expiry sees the rotated token.
  if (refreshedTokens) {
    const requestHeaders = new Headers(request.headers);
    requestHeaders.set(
      "cookie",
      buildUpdatedCookieHeader(request, refreshedTokens)
    );
    const response = NextResponse.next({
      request: { headers: requestHeaders },
    });
    applyRefreshedCookies(response, refreshedTokens);
    return response;
  }

  const response = NextResponse.next();
  if (shouldClearCookies) {
    applyClearedCookies(response);
  }
  return response;
}

export const config = {
  matcher: [
    "/((?!api|_next/static|_next/image|favicon.ico|.*\\.(?:svg|png|jpg|jpeg|gif|webp|woff|woff2|ico)$).*)",
  ],
};
