const IN_NUMBER_FORMATTER = new Intl.NumberFormat("en-IN", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

/** Format a numeric price using en-IN grouping and exactly 2 decimal places. */
export function formatPrice(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return IN_NUMBER_FORMATTER.format(value);
}

/** Format a percentage with an explicit +/- sign for non-zero values. */
export function formatPct(
  value: number | null | undefined,
  digits = 2
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  const fixed = Math.abs(value).toFixed(digits);
  if (Number(fixed) === 0) {
    return `${fixed}%`;
  }
  return value > 0 ? `+${fixed}%` : `-${fixed}%`;
}

/** Format a signed absolute point change using en-IN grouping and 2 decimal places. */
export function formatSignedPoints(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  const rounded = Number(Math.abs(value).toFixed(2));
  if (rounded === 0) {
    return IN_NUMBER_FORMATTER.format(0);
  }
  const formatted = IN_NUMBER_FORMATTER.format(Math.abs(value));
  return value > 0 ? `+${formatted}` : `-${formatted}`;
}
