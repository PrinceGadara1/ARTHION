export type SentimentKey = "positive" | "neutral" | "negative" | "unscored";

export interface SentimentBadgeMeta {
  key: SentimentKey;
  label: string;
  className: string;
}

const BADGE_MAP: Record<SentimentKey, SentimentBadgeMeta> = {
  positive: {
    key: "positive",
    label: "Positive",
    className: "border-positive/30 bg-positive/10 text-positive",
  },
  neutral: {
    key: "neutral",
    label: "Neutral",
    className:
      "border-border/80 bg-foreground/[0.06] text-foreground/80",
  },
  negative: {
    key: "negative",
    label: "Negative",
    className: "border-negative/30 bg-negative/10 text-negative",
  },
  unscored: {
    key: "unscored",
    label: "Unscored",
    className: "border-border/60 bg-background/50 text-muted",
  },
};

/**
 * Maps a FinBERT sentiment label to badge metadata.
 * Null, empty, or unknown labels always fall back to grey "Unscored".
 */
export function getSentimentBadge(
  rawLabel: string | null | undefined
): SentimentBadgeMeta {
  if (typeof rawLabel !== "string") {
    return BADGE_MAP.unscored;
  }
  const normalized = rawLabel.trim().toLowerCase();
  if (normalized === "positive") return BADGE_MAP.positive;
  if (normalized === "neutral") return BADGE_MAP.neutral;
  if (normalized === "negative") return BADGE_MAP.negative;
  return BADGE_MAP.unscored;
}
