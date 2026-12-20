export type NumberFormatSpec =
  | Intl.NumberFormatOptions
  | ((value: number) => string);

const DEFAULT_FORMAT: Intl.NumberFormatOptions = {
  maximumFractionDigits: 2,
};

/**
 * Pure formatting helper used by `AnimatedNumber` during spring roll frames
 * and static reduced-motion renders.
 */
export function formatForRoll(
  value: number,
  format?: NumberFormatSpec,
  locale = "en-IN"
): string {
  if (!Number.isFinite(value)) {
    return "—";
  }

  if (typeof format === "function") {
    return format(value);
  }

  return new Intl.NumberFormat(locale, format ?? DEFAULT_FORMAT).format(value);
}
