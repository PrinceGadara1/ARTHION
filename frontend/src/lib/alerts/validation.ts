export const ALERT_MIN_MULTIPLIER = 0.2;
export const ALERT_MAX_MULTIPLIER = 5;

export interface AlertPriceBounds {
  min: number;
  max: number;
}

export type AlertPriceValidationResult =
  | { ok: true; value: number }
  | { ok: false; error: string };

/**
 * Compute the allowed alert target range (0.2x to 5x) from the reference last close.
 */
export function getAlertPriceBounds(
  lastClose: number | null | undefined
): AlertPriceBounds | null {
  if (
    typeof lastClose !== "number" ||
    !Number.isFinite(lastClose) ||
    lastClose <= 0
  ) {
    return null;
  }
  return {
    min: lastClose * ALERT_MIN_MULTIPLIER,
    max: lastClose * ALERT_MAX_MULTIPLIER,
  };
}

/**
 * Client-side mirror of the backend price sanity rule (0.2x to 5x of last close).
 */
export function validateAlertPrice(
  rawInput: string,
  lastClose: number | null | undefined
): AlertPriceValidationResult {
  const bounds = getAlertPriceBounds(lastClose);
  if (!bounds) {
    return {
      ok: false,
      error: "Reference close price is unavailable for this stock.",
    };
  }

  const trimmed = rawInput.trim();
  if (trimmed.length === 0) {
    return { ok: false, error: "Enter a target price." };
  }

  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(trimmed)) {
    return { ok: false, error: "Enter a valid number." };
  }

  const value = Number(trimmed);
  if (!Number.isFinite(value)) {
    return { ok: false, error: "Enter a valid number." };
  }

  if (value <= 0) {
    return { ok: false, error: "Target price must be greater than zero." };
  }

  if (value < bounds.min || value > bounds.max) {
    return {
      ok: false,
      error: `Target price must be between ₹${bounds.min.toFixed(2)} (0.2×) and ₹${bounds.max.toFixed(2)} (5×) of the last close.`,
    };
  }

  return { ok: true, value };
}

/**
 * Map backend alert API errors (403 tier limit, 422 range, 429 rate limit) to readable text.
 */
export function mapAlertApiErrorMessage(
  status: number,
  backendMessage: string,
  retryAfter: string | null = null
): string {
  const normalized = backendMessage.trim();

  if (status === 403) {
    if (/limit/i.test(normalized)) {
      return "Alert limit reached for your plan. Cancel or delete an active alert before adding another.";
    }
    return normalized || "You do not have permission to perform this action.";
  }

  if (status === 422) {
    if (/0\.2|5(?:\.0)?\s*[x×]|range|target_price|between|close/i.test(normalized)) {
      return "Target price must be between 0.2× and 5× of the latest close price.";
    }
    return normalized || "Please check your alert details and try again.";
  }

  if (status === 429) {
    return retryAfter
      ? `Too many alert requests. Try again in ${retryAfter}s.`
      : "Too many alert requests. Please try again shortly.";
  }

  return normalized || `Request failed (${status}).`;
}
