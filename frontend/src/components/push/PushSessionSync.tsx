"use client";

import { useEffect } from "react";

import {
  PUSH_SYNC_STORAGE_KEY,
  syncExistingSubscription,
} from "@/lib/push/client";

interface PushSessionSyncProps {
  userId: number;
}

/**
 * Rendered only for authenticated users (via UserMenu in Topbar inside RootLayout).
 * Re-POSTs an already-granted browser push subscription once per tab session
 * so rotated endpoints or ownership changes heal silently. Never registers a worker.
 */
export function PushSessionSync({ userId }: PushSessionSyncProps) {
  useEffect(() => {
    const marker = String(userId);
    try {
      if (window.sessionStorage.getItem(PUSH_SYNC_STORAGE_KEY) === marker) {
        return;
      }
      window.sessionStorage.setItem(PUSH_SYNC_STORAGE_KEY, marker);
    } catch {
      return;
    }

    void syncExistingSubscription();
  }, [userId]);

  return null;
}
