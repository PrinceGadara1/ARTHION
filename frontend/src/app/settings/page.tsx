import { Settings } from "lucide-react";
import type { Metadata } from "next";
import Link from "next/link";

import { GlassCard } from "@/components/motion/GlassCard";
import { NotificationsPanel } from "@/components/settings/NotificationsPanel";
import { apiFetch } from "@/lib/api";
import { requireUser } from "@/lib/session";
import type { components } from "@/types/api";

type PushPublicKeyResponse = components["schemas"]["PushPublicKeyResponse"];

export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "Settings",
  description: "Manage your ARTHION account and notification preferences.",
};

export default async function SettingsPage() {
  const user = await requireUser("/settings");

  let vapidPublicKey: string | null = null;
  try {
    const keyResponse = await apiFetch<PushPublicKeyResponse>("/push/public-key", {
      revalidate: 3600,
    });
    vapidPublicKey = keyResponse.public_key || null;
  } catch {
    vapidPublicKey = null;
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <GlassCard className="p-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-border/80 bg-background/60 text-accent">
            <Settings className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="font-display text-3xl tracking-tight text-foreground">
              Settings
            </h1>
            <p className="text-sm text-muted">
              Account details and browser alert preferences.
            </p>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-2 text-sm text-muted">
          <span>Signed in as</span>
          <span className="font-mono font-medium text-foreground">
            {user.email}
          </span>
          <span className="rounded-full border border-accent/30 bg-accent/10 px-2.5 py-0.5 text-xs font-medium uppercase text-accent">
            {user.tier}
          </span>
        </div>

        <div className="mt-5 flex flex-wrap gap-4 border-t border-border/60 pt-4 text-sm">
          <Link
            href="/watchlist"
            className="font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            Watchlist
          </Link>
          <Link
            href="/"
            className="text-muted hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            Markets
          </Link>
        </div>
      </GlassCard>

      <NotificationsPanel vapidPublicKey={vapidPublicKey} />
    </div>
  );
}
