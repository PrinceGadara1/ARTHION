export const WS_BACKOFF_BASE_MS = 1_000;
export const WS_BACKOFF_MAX_MS = 30_000;
export const WS_BACKOFF_JITTER = 0.25;

/**
 * Compute an exponential reconnect delay starting at 1 s, capped at 30 s,
 * with +/-25% jitter. Inject `random` for deterministic tests.
 */
export function nextDelay(
  attempt: number,
  random: () => number = Math.random
): number {
  const safeAttempt = Number.isFinite(attempt) ? Math.max(0, Math.floor(attempt)) : 0;
  const base = Math.min(WS_BACKOFF_MAX_MS, WS_BACKOFF_BASE_MS * Math.pow(2, safeAttempt));
  const clampedRandom = Math.max(0, Math.min(1, random()));
  const factor = 1 - WS_BACKOFF_JITTER + clampedRandom * (2 * WS_BACKOFF_JITTER);
  return Math.round(base * factor);
}
