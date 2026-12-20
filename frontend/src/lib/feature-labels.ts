export const FEATURE_LABELS: Record<string, string> = {
  // Technical indicators & price action
  rsi_14: "RSI (14)",
  sma_20: "SMA 20",
  sma_50: "SMA 50",
  sma_200: "SMA 200",
  macd: "MACD",
  macd_signal: "MACD Signal",
  macd_hist: "MACD Histogram",
  bb_upper: "Bollinger Upper",
  bb_middle: "Bollinger Middle",
  bb_lower: "Bollinger Lower",
  bb_width: "Bollinger Width",
  bb_pos: "Bollinger Position",
  ret_1d: "1-day Return",
  ret_5d: "5-day Return",
  ret_10d: "10-day Return",
  ret_20d: "20-day Return",
  vol_20d: "20-day Volatility",
  atr_14: "ATR (14)",
  volume_ratio: "Volume Ratio",
  dist_sma20: "Distance from SMA 20",
  dist_sma50: "Distance from SMA 50",
  dist_sma200: "Distance from SMA 200",

  // Sentiment & news
  finbert_score: "News Sentiment (FinBERT)",
  vader_score: "News Sentiment (VADER)",
  n_articles: "News Article Count",
  has_news: "News Coverage",
  sent_3d_mean: "3-day Avg Sentiment",

  // Institutional flows
  fii_net: "FII Net Flow",
  dii_net: "DII Net Flow",
  fii_z_5d: "FII Flow Z-score (5d)",
  dii_z_5d: "DII Flow Z-score (5d)",

  // NIFTY / macro features (from CONTEXT.md)
  nifty_ret_1d: "NIFTY 1-day Return",
  nifty_ret_5d: "NIFTY 5-day Return",
  nifty_ret_20d: "NIFTY 20-day Return",
  nifty_rsi_14: "NIFTY RSI (14)",
  nifty_vol_20d: "NIFTY 20-day Volatility",
  nifty_dist_ma50: "NIFTY Distance from MA50",
  const_vw_ret_1d: "Constituent VW Return (1d)",
  breadth_1d: "Market Breadth (1d)",
  breadth_5d: "Market Breadth (5d)",
  indiavix_level: "India VIX",
  indiavix_chg_1d: "India VIX Change (1d)",
  usdinr_ret_1d: "USD/INR Return (1d)",
  brent_ret_1d: "Brent Crude Return (1d)",
  spx_ret_1d: "S&P 500 Return (1d)",
  day_of_week: "Day of Week",
};

const ACRONYMS = new Set([
  "rsi",
  "macd",
  "sma",
  "ema",
  "atr",
  "adx",
  "vwap",
  "fii",
  "dii",
  "spx",
  "nifty",
  "nse",
  "bse",
  "pe",
  "pb",
  "roe",
  "bb",
  "vw",
  "ma",
]);

function prettifyToken(token: string): string {
  const lower = token.toLowerCase();
  if (ACRONYMS.has(lower)) {
    return lower.toUpperCase();
  }
  if (/^\d+[dwmy]$/.test(lower)) {
    return lower;
  }
  if (/^\d+$/.test(lower)) {
    return lower;
  }
  return lower.charAt(0).toUpperCase() + lower.slice(1);
}

/**
 * Fallback prettifier for unmapped snake_case feature names.
 */
export function prettifyFeatureName(feature: string): string {
  const trimmed = feature.trim();
  if (!trimmed) {
    return "Unknown Feature";
  }
  const parts = trimmed.split("_").filter((part) => part.length > 0);
  if (parts.length === 0) {
    return "Unknown Feature";
  }
  return parts.map(prettifyToken).join(" ");
}

/**
 * Maps a raw model feature key to a human-readable label, falling back
 * to a snake_case prettifier when not present in `FEATURE_LABELS`.
 */
export function formatFeatureLabel(feature: string): string {
  const key = feature.trim();
  if (Object.hasOwn(FEATURE_LABELS, key)) {
    return FEATURE_LABELS[key];
  }
  return prettifyFeatureName(key);
}
