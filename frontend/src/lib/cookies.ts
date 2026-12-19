import "server-only";

import { cookies } from "next/headers";

export const ACCESS_COOKIE = "sx_access";
export const REFRESH_COOKIE = "sx_refresh";
export const REFRESH_MAX_AGE_SECONDS = 7 * 24 * 60 * 60;

export interface AuthTokenPair {
  access_token: string;
  refresh_token: string;
  expires_in: number;
}

export interface AuthCookieOptions {
  httpOnly: true;
  sameSite: "lax";
  path: "/";
  secure: boolean;
  maxAge: number;
}

export function buildAuthCookieOptions(
  maxAge: number,
  nodeEnv: string | undefined = process.env.NODE_ENV
): AuthCookieOptions {
  return {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    secure: nodeEnv === "production",
    maxAge,
  };
}

export async function getAuthCookies(): Promise<{
  accessToken: string | null;
  refreshToken: string | null;
}> {
  const cookieStore = await cookies();
  return {
    accessToken: cookieStore.get(ACCESS_COOKIE)?.value ?? null,
    refreshToken: cookieStore.get(REFRESH_COOKIE)?.value ?? null,
  };
}

export async function setAuthCookies(tokens: AuthTokenPair): Promise<void> {
  const cookieStore = await cookies();
  cookieStore.set(
    ACCESS_COOKIE,
    tokens.access_token,
    buildAuthCookieOptions(tokens.expires_in)
  );
  cookieStore.set(
    REFRESH_COOKIE,
    tokens.refresh_token,
    buildAuthCookieOptions(REFRESH_MAX_AGE_SECONDS)
  );
}

export async function clearAuthCookies(): Promise<void> {
  const cookieStore = await cookies();
  cookieStore.set(ACCESS_COOKIE, "", buildAuthCookieOptions(0));
  cookieStore.set(REFRESH_COOKIE, "", buildAuthCookieOptions(0));
}
