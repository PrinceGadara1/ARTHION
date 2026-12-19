import Link from "next/link";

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
      <div className="flex items-center gap-2">
        <Link
          href="/login"
          className="rounded-lg border border-border px-2.5 py-1.5 text-xs font-medium text-foreground transition hover:bg-background"
        >
          Login
        </Link>
        <Link
          href="/register"
          className="rounded-lg bg-accent px-2.5 py-1.5 text-xs font-medium text-white transition hover:opacity-90"
        >
          Register
        </Link>
      </div>
    );
  }

  return (
    <div className="flex items-center gap-2.5">
      <span className="hidden max-w-[180px] truncate text-xs text-muted sm:inline">
        {user.email}
      </span>
      <LogoutButton />
    </div>
  );
}
