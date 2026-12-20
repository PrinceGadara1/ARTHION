const IN_NUMBER_FORMATTER = new Intl.NumberFormat("en-IN", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const IN_CRORE_FORMATTER = new Intl.NumberFormat("en-IN", {
  maximumFractionDigits: 0,
});

const IN_LAKH_CRORE_FORMATTER = new Intl.NumberFormat("en-IN", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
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

/**
 * Format a rupee amount (e.g. market cap) using the Indian crore / lakh crore
 * system: e.g. 1.24e13 -> "Rs 12.4 lakh cr", 8.5e11 -> "Rs 85,000 cr".
 */
export function formatCrore(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  const sign = value < 0 ? "-" : "";
  const crores = Math.abs(value) / 1e7;
  if (crores === 0) {
    return "Rs 0 cr";
  }
  if (crores >= 1e5) {
    const lakhCrores = crores / 1e5;
    return `${sign}Rs ${IN_LAKH_CRORE_FORMATTER.format(lakhCrores)} lakh cr`;
  }
  if (crores >= 1) {
    return `${sign}Rs ${IN_CRORE_FORMATTER.format(crores)} cr`;
  }
  if (crores >= 0.01) {
    return `${sign}Rs ${crores.toFixed(2)} cr`;
  }
  return `${sign}Rs <0.01 cr`;
}

/** Format a financial ratio (P/E, P/B, D/E) to 2 dp, or "N/A" when missing. */
export function formatRatio(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  const rounded = Number(Math.abs(value).toFixed(2));
  if (rounded === 0) {
    return IN_NUMBER_FORMATTER.format(0);
  }
  return IN_NUMBER_FORMATTER.format(value);
}

/**
 * Format a fractional rate (0.12 = 12%) as a signed percent string.
 * Returns "N/A" when null, undefined, or non-finite.
 */
export function formatFraction(
  value: number | null | undefined,
  digits = 2
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  return formatPct(value * 100, digits);
}
