const NAIVE_DATETIME_REGEX = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/;
const DATE_ONLY_REGEX = /^\d{4}-\d{2}-\d{2}$/;

const IST_FULL_FMT = new Intl.DateTimeFormat("en-IN", {
  timeZone: "Asia/Kolkata",
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

/**
 * Parses an ISO timestamp into a `Date`. Naive timestamps without a timezone
 * offset (e.g. `published_ist` from MongoDB) are normalized as `+05:30` (IST)
 * so SSR and browser renders agree regardless of host timezone.
 */
export function parseTimestamp(
  input: string | Date | null | undefined
): Date | null {
  if (!input) {
    return null;
  }
  if (input instanceof Date) {
    return Number.isNaN(input.getTime()) ? null : input;
  }
  const trimmed = input.trim();
  if (!trimmed) {
    return null;
  }

  let normalized = trimmed;
  if (DATE_ONLY_REGEX.test(trimmed)) {
    normalized = `${trimmed}T00:00:00+05:30`;
  } else if (NAIVE_DATETIME_REGEX.test(trimmed)) {
    normalized = `${trimmed.replace(" ", "T")}+05:30`;
  }

  const parsed = new Date(normalized);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

const MINUTE = 60;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
const MONTH = 30 * DAY;
const YEAR = 365 * DAY;

/**
 * Pure relative-time formatter (e.g. "just now", "3h ago", "2d ago").
 */
export function formatRelativeTime(
  input: string | Date | null | undefined,
  now: Date | number = Date.now()
): string {
  const target = parseTimestamp(input);
  if (!target) {
    return "";
  }
  const nowMs = now instanceof Date ? now.getTime() : now;
  if (!Number.isFinite(nowMs)) {
    return "";
  }

  const diffSec = Math.round((nowMs - target.getTime()) / 1000);
  if (diffSec < -MINUTE) {
    const ahead = Math.abs(diffSec);
    if (ahead < HOUR) return `in ${Math.floor(ahead / MINUTE)}m`;
    if (ahead < DAY) return `in ${Math.floor(ahead / HOUR)}h`;
    return `in ${Math.floor(ahead / DAY)}d`;
  }

  if (diffSec < MINUTE) return "just now";
  if (diffSec < HOUR) return `${Math.floor(diffSec / MINUTE)}m ago`;
  if (diffSec < DAY) return `${Math.floor(diffSec / HOUR)}h ago`;
  if (diffSec < MONTH) return `${Math.floor(diffSec / DAY)}d ago`;
  if (diffSec < YEAR) return `${Math.floor(diffSec / MONTH)}mo ago`;
  return `${Math.floor(diffSec / YEAR)}y ago`;
}

/**
 * Formats a timestamp as a full date/time string in IST for tooltips.
 */
export function formatIstDateTime(
  input: string | Date | null | undefined
): string {
  const target = parseTimestamp(input);
  if (!target) {
    return "";
  }
  return `${IST_FULL_FMT.format(target)} IST`;
}
