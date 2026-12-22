import type { components } from "@/types/api";

export type AlertStatus = components["schemas"]["AlertItem"]["status"];

export interface AlertStatusChip {
  label: string;
  classes: string;
  dotClass: string;
}

const IST_FORMATTER = new Intl.DateTimeFormat("en-IN", {
  timeZone: "Asia/Kolkata",
  day: "2-digit",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  hour12: true,
});

export function getAlertStatusChip(status: string | null | undefined): AlertStatusChip {
  const normalized = status?.trim().toLowerCase();

  if (normalized === "active") {
    return {
      label: "Active",
      classes: "border-accent/40 bg-accent/10 text-accent",
      dotClass: "bg-accent",
    };
  }
  if (normalized === "triggered") {
    return {
      label: "Triggered",
      classes: "border-positive/40 bg-positive/10 text-positive",
      dotClass: "bg-positive",
    };
  }
  if (normalized === "cancelled") {
    return {
      label: "Cancelled",
      classes: "border-border/80 bg-background/50 text-muted",
      dotClass: "bg-muted",
    };
  }

  return {
    label: "Unknown",
    classes: "border-border/80 bg-background/50 text-muted",
    dotClass: "bg-muted",
  };
}

/**
 * Format an ISO timestamp in IST (`Asia/Kolkata`) for triggered alerts.
 */
export function formatAlertTimestampIST(
  iso: string | null | undefined
): string | null {
  if (!iso || typeof iso !== "string") {
    return null;
  }
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return null;
  }
  return `${IST_FORMATTER.format(date)} IST`;
}
