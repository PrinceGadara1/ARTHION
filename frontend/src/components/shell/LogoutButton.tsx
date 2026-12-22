"use client";

import { LogOut } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { clearPushSyncFlag, unsubscribeFromPush } from "@/lib/push/client";

const UNSUBSCRIBE_TIMEOUT_MS = 3_000;

export function LogoutButton() {
  const router = useRouter();
  const [pending, setPending] = useState(false);

  async function handleLogout() {
    if (pending) {
      return;
    }
    setPending(true);
    try {
      // A browser push subscription must not keep receiving the previous user's alerts.
      let timerId: number | undefined;
      try {
        await Promise.race([
          unsubscribeFromPush({ timeoutMs: UNSUBSCRIBE_TIMEOUT_MS }),
          new Promise<void>((resolve) => {
            timerId = window.setTimeout(resolve, UNSUBSCRIBE_TIMEOUT_MS);
          }),
        ]);
      } catch {
        // Never block logout if unsubscribing fails or times out.
      } finally {
        if (timerId !== undefined) {
          window.clearTimeout(timerId);
        }
      }
      clearPushSyncFlag();
      await fetch("/api/auth/logout", { method: "POST" });
    } finally {
      setPending(false);
      router.refresh();
    }
  }

  return (
    <button
      type="button"
      onClick={handleLogout}
      disabled={pending}
      aria-label="Log out"
      className="inline-flex items-center gap-1.5 rounded-full border border-border/80 bg-card/60 px-3 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-accent/40 hover:bg-card disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
    >
      <LogOut className="h-3.5 w-3.5 text-muted" aria-hidden="true" />
      <span>{pending ? "Logging out..." : "Logout"}</span>
    </button>
  );
}
