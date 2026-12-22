"use client";

import {
  ArrowDownRight,
  ArrowUpRight,
  Ban,
  Bell,
  RotateCcw,
  Trash2,
} from "lucide-react";
import Link from "next/link";

import { GlassCard } from "@/components/motion/GlassCard";
import type { AlertItem, AlertsListResponse } from "@/lib/alerts/cache";
import {
  useAlerts,
  useDeleteAlert,
  useUpdateAlertStatus,
} from "@/lib/alerts/hooks";
import { formatAlertTimestampIST, getAlertStatusChip } from "@/lib/alerts/status";
import { formatPrice } from "@/lib/format";

function AlertRow({ alert }: { alert: AlertItem }) {
  const updateStatus = useUpdateAlertStatus();
  const deleteAlert = useDeleteAlert();
  const chip = getAlertStatusChip(alert.status);
  const isAbove = alert.direction === "above";
  const DirectionIcon = isAbove ? ArrowUpRight : ArrowDownRight;
  const triggeredAtIST = formatAlertTimestampIST(alert.triggered_at);
  const rowBusy = updateStatus.isPending || deleteAlert.isPending;

  return (
    <li className="py-3.5 first:pt-0 last:pb-0">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Link
              href={`/stocks/${encodeURIComponent(alert.symbol)}`}
              className="rounded-sm font-mono text-sm font-semibold tracking-tight text-foreground transition-colors hover:text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              {alert.symbol}
            </Link>
            <span className="inline-flex items-center gap-1 font-mono text-xs tabular-nums text-muted">
              <DirectionIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="capitalize">{alert.direction}</span>
              <span className="font-semibold text-foreground">
                {formatPrice(alert.target_price)}
              </span>
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium ${chip.classes}`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${chip.dotClass}`}
                aria-hidden="true"
              />
              {chip.label}
            </span>
          </div>

          {alert.status === "triggered" &&
            (alert.triggered_price !== null &&
            alert.triggered_price !== undefined ? (
              <p className="font-mono text-xs tabular-nums text-muted">
                Triggered at{" "}
                <span className="text-positive">
                  {formatPrice(alert.triggered_price)}
                </span>
                {triggeredAtIST ? ` · ${triggeredAtIST}` : ""}
              </p>
            ) : (
              triggeredAtIST && (
                <p className="font-mono text-xs tabular-nums text-muted">
                  Triggered · {triggeredAtIST}
                </p>
              )
            ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {alert.status === "active" ? (
            <button
              type="button"
              disabled={rowBusy}
              onClick={() =>
                updateStatus.mutate({ id: alert.id, status: "cancelled" })
              }
              aria-label={`Cancel ${alert.symbol} alert at ${alert.target_price}`}
              className="inline-flex h-8 items-center gap-1 rounded-full border border-border/80 bg-background/50 px-3 text-xs font-medium text-foreground transition-colors hover:border-accent/50 hover:text-accent disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <Ban className="h-3 w-3" aria-hidden="true" />
              <span>Cancel</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={rowBusy}
              onClick={() =>
                updateStatus.mutate({ id: alert.id, status: "active" })
              }
              aria-label={`Re-arm ${alert.symbol} alert at ${alert.target_price}`}
              className="inline-flex h-8 items-center gap-1 rounded-full border border-border/80 bg-background/50 px-3 text-xs font-medium text-foreground transition-colors hover:border-positive/50 hover:text-positive disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              <span>Re-arm</span>
            </button>
          )}

          <button
            type="button"
            disabled={rowBusy}
            onClick={() => deleteAlert.mutate(alert.id)}
            aria-label={`Delete ${alert.symbol} alert at ${alert.target_price}`}
            title="Delete alert"
            className="inline-flex h-8 w-8 items-center justify-center rounded-full border border-border/80 bg-background/50 text-muted transition-colors hover:border-negative/50 hover:bg-negative/10 hover:text-negative disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>
    </li>
  );
}

function AlertsSkeleton() {
  return (
    <GlassCard className="p-5 sm:p-6" aria-busy="true" aria-label="Loading alerts">
      <div className="space-y-4">
        {[0, 1].map((idx) => (
          <div
            key={idx}
            className="flex flex-wrap items-center justify-between gap-3"
          >
            <div className="flex items-center gap-2.5">
              <div className="h-4 w-20 animate-pulse rounded bg-border/60 motion-reduce:animate-none" />
              <div className="h-4 w-28 animate-pulse rounded bg-border/45 motion-reduce:animate-none" />
              <div className="h-5 w-16 animate-pulse rounded-full bg-border/40 motion-reduce:animate-none" />
            </div>
            <div className="flex items-center gap-2">
              <div className="h-8 w-20 animate-pulse rounded-full bg-border/45 motion-reduce:animate-none" />
              <div className="h-8 w-8 animate-pulse rounded-full bg-border/40 motion-reduce:animate-none" />
            </div>
          </div>
        ))}
      </div>
    </GlassCard>
  );
}

export function AlertsSection({
  initialData,
}: {
  initialData?: AlertsListResponse;
}) {
  const { data, isLoading, isError, error, refetch } = useAlerts({
    initialData,
  });

  const items = data?.items ?? [];

  return (
    <section aria-labelledby="alerts-heading" className="space-y-4 pt-2">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2
            id="alerts-heading"
            className="font-display text-3xl leading-none tracking-tight text-foreground"
          >
            Alerts
          </h2>
          <p className="mt-1 text-sm text-muted">
            Manage price triggers and re-arm past alerts.
          </p>
        </div>

        {data && (
          <p className="font-mono text-xs tabular-nums text-muted">
            {data.active_count} / {data.limit} active
          </p>
        )}
      </div>

      {isError && !data ? (
        <GlassCard className="flex flex-wrap items-center justify-between gap-3 p-6 text-sm text-muted">
          <span>{error?.message || "Unable to load your alerts right now."}</span>
          <button
            type="button"
            onClick={() => void refetch()}
            className="rounded-full border border-border bg-card px-4 py-1.5 text-xs font-medium text-foreground transition-colors hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
          >
            Retry
          </button>
        </GlassCard>
      ) : isLoading ? (
        <AlertsSkeleton />
      ) : items.length === 0 ? (
        <GlassCard className="flex flex-col items-center px-6 py-10 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full border border-accent/35 bg-accent/10 text-accent">
            <Bell className="h-5 w-5" aria-hidden="true" />
          </div>
          <h3 className="mt-4 text-base font-semibold text-foreground">
            No price alerts yet
          </h3>
          <p className="mt-1 max-w-md text-sm text-muted">
            Open any stock page and click{" "}
            <span className="font-medium text-foreground">Set alert</span> to
            get notified when it crosses your target price.
          </p>
          <div className="mt-4 flex flex-wrap items-center justify-center gap-3">
            <Link
              href="/screener"
              className="inline-flex items-center rounded-full border border-border bg-card/80 px-4 py-2 text-xs font-medium text-foreground transition-colors hover:border-accent/50 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              Browse Screener
            </Link>
            <Link
              href="/settings"
              className="inline-flex items-center rounded-full text-xs font-medium text-accent hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              Notification settings
            </Link>
          </div>
        </GlassCard>
      ) : (
        <GlassCard className="p-5 sm:p-6">
          <ul className="divide-y divide-border/60">
            {items.map((alert) => (
              <AlertRow key={alert.id} alert={alert} />
            ))}
          </ul>
        </GlassCard>
      )}

      <p className="text-xs text-muted">
        Alerts use delayed quotes and are not investment advice.
      </p>
    </section>
  );
}
