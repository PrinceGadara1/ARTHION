import Link from "next/link";

import { PushSessionSync } from "@/components/push/PushSessionSync";
import { LogoutButton } from "@/components/shell/LogoutButton";
import { getUser } from "@/lib/session";

export async function UserMenu() {
  let user = null;
  try {
    user = await getUser();
  } catch {
    // Keep the shell usable even if the backend is temporarily unreachable.
    user = null;
  }

  if (!user) {
    return (
      <div className="flex items-center gap-1.5 sm:gap-2">
        <Link
          href="/login"
          className="rounded-full border border-border/80 bg-card/60 px-2.5 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-accent/40 hover:bg-card sm:px-3 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        >
          Login
        </Link>
        <Link
          href="/register"
          className="rounded-full bg-accent px-2.5 py-1.5 text-xs font-semibold text-accent-foreground shadow-sm transition-opacity hover:opacity-90 sm:px-3 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        >
          Register
        </Link>
      </div>
    );
  }

  return (
    <div className="flex items-center gap-2.5">
      <PushSessionSync userId={user.id} />
      <span className="hidden max-w-[180px] truncate font-mono text-xs text-muted sm:inline">
        {user.email}
      </span>
      <LogoutButton />
    </div>
  );
}
