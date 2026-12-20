"use client";

import {
  AlertCircle,
  ExternalLink,
  HelpCircle,
  Minus,
  Newspaper,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { useMemo, useState } from "react";

import { GlassCard } from "@/components/motion/GlassCard";
import {
  formatIstDateTime,
  formatRelativeTime,
  parseTimestamp,
} from "@/lib/relative-time";
import { getSentimentBadge, type SentimentKey } from "@/lib/sentiment";
import type { components } from "@/types/api";

type NewsArticleItem = components["schemas"]["NewsArticleItem"];

type FilterOption = "all" | "positive" | "neutral" | "negative";

interface NewsFeedProps {
  symbol: string;
  articles: NewsArticleItem[];
  fetchedAtIso: string;
  error?: boolean;
}

const FILTERS: ReadonlyArray<{ key: FilterOption; label: string }> = [
  { key: "all", label: "All" },
  { key: "positive", label: "Positive" },
  { key: "neutral", label: "Neutral" },
  { key: "negative", label: "Negative" },
];

function safeExternalUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.toString();
    }
  } catch {
    return null;
  }
  return null;
}

function SentimentIcon({ sentimentKey }: { sentimentKey: SentimentKey }) {
  if (sentimentKey === "positive") {
    return <TrendingUp className="h-3 w-3" aria-hidden="true" />;
  }
  if (sentimentKey === "negative") {
    return <TrendingDown className="h-3 w-3" aria-hidden="true" />;
  }
  if (sentimentKey === "neutral") {
    return <Minus className="h-3 w-3" aria-hidden="true" />;
  }
  return <HelpCircle className="h-3 w-3" aria-hidden="true" />;
}

export function NewsFeed({
  symbol,
  articles,
  fetchedAtIso,
  error = false,
}: NewsFeedProps) {
  const [filter, setFilter] = useState<FilterOption>("all");

  const referenceNow = useMemo(
    () => parseTimestamp(fetchedAtIso) ?? new Date(0),
    [fetchedAtIso]
  );

  const enriched = useMemo(() => {
    const rows = articles.map((article, idx) => {
      const badge = getSentimentBadge(article.sentiment?.finbert_label);
      const parsedDate = parseTimestamp(article.published_at);
      return {
        id: `${article.url ?? "article"}-${idx}`,
        article,
        badge,
        sortMs: parsedDate ? parsedDate.getTime() : -Infinity,
        relativeTime: formatRelativeTime(article.published_at, referenceNow),
        fullIstTime: formatIstDateTime(article.published_at),
        safeUrl: safeExternalUrl(article.url),
      };
    });
    rows.sort((a, b) => b.sortMs - a.sortMs);
    return rows;
  }, [articles, referenceNow]);

  const counts = useMemo(() => {
    const tally: Record<FilterOption, number> = {
      all: enriched.length,
      positive: 0,
      neutral: 0,
      negative: 0,
    };
    for (const row of enriched) {
      if (row.badge.key === "positive") tally.positive += 1;
      else if (row.badge.key === "neutral") tally.neutral += 1;
      else if (row.badge.key === "negative") tally.negative += 1;
    }
    return tally;
  }, [enriched]);

  const visible = useMemo(() => {
    if (filter === "all") return enriched;
    return enriched.filter((row) => row.badge.key === filter);
  }, [enriched, filter]);

  return (
    <GlassCard className="p-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div className="flex items-center gap-2">
          <Newspaper className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            Recent News
          </h2>
          {!error && (
            <span className="font-mono text-[11px] tabular-nums text-muted">
              ({enriched.length})
            </span>
          )}
        </div>

        {!error && enriched.length > 0 && (
          <div
            role="group"
            aria-label="Filter news by sentiment"
            className="flex flex-wrap items-center gap-1.5"
          >
            {FILTERS.map((item) => {
              const active = filter === item.key;
              return (
                <button
                  key={item.key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setFilter(item.key)}
                  className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                    active
                      ? "border-accent/60 bg-accent/15 text-accent"
                      : "border-border/70 bg-background/40 text-muted hover:border-foreground/30 hover:text-foreground"
                  }`}
                >
                  {item.label}{" "}
                  <span className="font-mono tabular-nums opacity-80">
                    {counts[item.key]}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {error ? (
        <div
          role="alert"
          className="mt-4 flex items-center gap-2 rounded-xl border border-negative/30 bg-negative/10 px-4 py-3 text-sm text-negative"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>Unable to load recent news for {symbol}.</span>
        </div>
      ) : enriched.length === 0 ? (
        <p className="mt-4 text-sm text-muted">
          No recent news articles are linked to {symbol}.
        </p>
      ) : visible.length === 0 ? (
        <p className="mt-4 text-sm text-muted">
          No {filter} news articles found for {symbol}.
        </p>
      ) : (
        <ul className="mt-4 divide-y divide-border/50">
          {visible.map(({ id, article, badge, relativeTime, fullIstTime, safeUrl }) => {
            const headline = (article.headline ?? "").trim() || "Untitled article";
            const summary = (article.summary ?? "").trim();
            const source = (article.source ?? "").trim();

            return (
              <li key={id} className="py-4 first:pt-1 last:pb-1">
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-medium ${badge.className}`}
                  >
                    <SentimentIcon sentimentKey={badge.key} />
                    {badge.label}
                  </span>
                  {source && <span className="font-medium text-foreground/75">{source}</span>}
                  {relativeTime && (
                    <time
                      dateTime={article.published_at ?? undefined}
                      title={fullIstTime || undefined}
                      className="font-mono tabular-nums"
                    >
                      {relativeTime}
                    </time>
                  )}
                </div>

                <h3 className="mt-2 text-sm font-medium leading-snug text-foreground">
                  {safeUrl ? (
                    <a
                      href={safeUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-baseline gap-1.5 transition-colors hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                    >
                      <span>{headline}</span>
                      <ExternalLink
                        className="mt-0.5 inline h-3 w-3 shrink-0 self-center opacity-60"
                        aria-hidden="true"
                      />
                    </a>
                  ) : (
                    <span>{headline}</span>
                  )}
                </h3>

                {summary && (
                  <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-muted">
                    {summary}
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </GlassCard>
  );
}
