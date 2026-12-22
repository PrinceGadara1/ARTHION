import { safeNextPath } from "@/lib/safe-next";

export const PROTECTED_PATHS = ["/watchlist", "/settings"] as const;
export const AUTH_PATHS = ["/login", "/register"] as const;

export function isProtectedPath(pathname: string): boolean {
  return PROTECTED_PATHS.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`)
  );
}

export function isAuthPath(pathname: string): boolean {
  return AUTH_PATHS.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`)
  );
}

export function buildLoginRedirectPath(pathname: string, search = ""): string {
  const safeNext = safeNextPath(`${pathname}${search}`);
  return `/login?next=${encodeURIComponent(safeNext)}`;
}
