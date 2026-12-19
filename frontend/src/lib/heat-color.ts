export const HEAT_CLAMP = 3;

/**
 * Map a daily sector percentage change to a theme-aware CSS background colour.
 * Clamps input to [-3, +3] and blends CSS-variable tokens so cells stay
 * readable in both light and dark themes.
 */
export function heatColor(pct: number): string {
  if (!Number.isFinite(pct) || pct === 0) {
    return "var(--card)";
  }
  const clamped = Math.max(-HEAT_CLAMP, Math.min(HEAT_CLAMP, pct));
  const ratio = Math.abs(clamped) / HEAT_CLAMP;
  // Blend 12%..48% with var(--card) so foreground text maintains contrast.
  const mixPct = Math.round(12 + ratio * 36);
  const token = clamped > 0 ? "var(--positive)" : "var(--negative)";
  return `color-mix(in srgb, ${token} ${mixPct}%, var(--card))`;
}
