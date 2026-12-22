"use client";

import { Star } from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { isInWatchlist } from "@/lib/watchlist/cache";
import { useToggleWatchlist, useWatchlist } from "@/lib/watchlist/hooks";

interface WatchlistStarProps {
  symbol: string;
  loggedIn: boolean;
  sector?: string | null;
  close?: number | null;
  dayChangePct?: number | null;
  signal?: string | null;
  confidence?: number | null;
  riskRating?: string | null;
}

const STAR_SPRING = { type: "spring", stiffness: 520, damping: 18 } as const;

export function WatchlistStar({
  symbol,
  loggedIn,
  sector = null,
  close = null,
  dayChangePct = null,
  signal = null,
  confidence = null,
  riskRating = null,
}: WatchlistStarProps) {
  const pathname = usePathname();
  const prefersReduced = useReducedMotion();

  const { data } = useWatchlist({ enabled: loggedIn });
  const watched = loggedIn && isInWatchlist(data, symbol);
  const toggleMutation = useToggleWatchlist(symbol, {
    sector,
    close,
    day_change_pct: dayChangePct,
    signal,
    confidence,
    risk_rating: riskRating,
  });

  const buttonClasses = `group relative inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-full border transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background ${
    watched
      ? "border-accent/55 bg-accent/15 text-accent shadow-[0_0_20px_-4px_rgb(var(--accent)/0.6)]"
      : "border-border/80 bg-background/50 text-muted hover:border-accent/45 hover:text-accent"
  }`;

  if (!loggedIn) {
    const nextPath = pathname || `/stocks/${encodeURIComponent(symbol)}`;
    const loginHref = `/login?next=${encodeURIComponent(nextPath)}`;
    return (
      <Link
        href={loginHref}
        title="Sign in to save to watchlist"
        aria-label={`Sign in to add ${symbol} to watchlist`}
        className={buttonClasses}
      >
        <Star className="h-[18px] w-[18px]" aria-hidden="true" />
      </Link>
    );
  }

  const label = watched
    ? `Remove ${symbol} from watchlist`
    : `Add ${symbol} to watchlist`;
  const tooltip = watched ? "Remove from watchlist" : "Add to watchlist";

  const handleClick = () => {
    toggleMutation.mutate(watched ? "remove" : "add");
  };

  return (
    <button
      type="button"
      onClick={handleClick}
      aria-pressed={watched}
      aria-label={label}
      title={tooltip}
      className={buttonClasses}
    >
      {prefersReduced ? (
        <Star
          className={`h-[18px] w-[18px] ${watched ? "fill-accent text-accent" : ""}`}
          aria-hidden="true"
        />
      ) : (
        <m.span
          key={watched ? "saved" : "unsaved"}
          initial={{ scale: watched ? 0.65 : 1 }}
          animate={{ scale: 1 }}
          whileTap={{ scale: 0.85 }}
          transition={STAR_SPRING}
          className="flex items-center justify-center"
        >
          <Star
            className={`h-[18px] w-[18px] transition-colors ${watched ? "fill-accent text-accent" : ""}`}
            aria-hidden="true"
          />
        </m.span>
      )}
    </button>
  );
}
