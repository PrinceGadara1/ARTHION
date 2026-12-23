import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { cache, Suspense } from "react";

import { GlassCard } from "@/components/motion/GlassCard";
import { AnalysisCard } from "@/components/stock/AnalysisCard";
import { FundamentalsCard } from "@/components/stock/FundamentalsCard";
import { NewsFeed } from "@/components/stock/NewsFeed";
import { PriceChartClient } from "@/components/stock/PriceChartClient";
import { PriceChartSkeleton } from "@/components/stock/PriceChartSkeleton";
import { SetAlertButton } from "@/components/stock/SetAlertButton";
import { SignalCardClient } from "@/components/stock/SignalCardClient";
import { SignalTeaser } from "@/components/stock/SignalTeaser";
import { SimilarCompanies } from "@/components/stock/SimilarCompanies";
import { StockHero } from "@/components/stock/StockHero";
import { WatchlistStar } from "@/components/stock/WatchlistStar";
import { ApiError, apiFetch } from "@/lib/api";
import { getUser } from "@/lib/session";
import type { components } from "@/types/api";

type StockProfileResponse = components["schemas"]["StockProfileResponse"];
type StockListResponse = components["schemas"]["StockListResponse"];
type StockNewsResponse = components["schemas"]["StockNewsResponse"];
type SimilarStocksResponse = components["schemas"]["SimilarStocksResponse"];

export const dynamic = "force-dynamic";

const SYMBOL_REGEX = /^[A-Z0-9&-]{1,20}(?:\.NS)?$/;

const getProfile = cache(async (encoded: string) =>
  apiFetch<StockProfileResponse>(`/stocks/${encoded}`, { revalidate: 60 })
);

const getListSnapshot = cache(async () =>
  apiFetch<StockListResponse>("/stocks", { revalidate: 60 }).catch(() => null)
);

const getCurrentUser = cache(async () => getUser().catch(() => null));

function parseSymbol(raw: string): string | null {
  let decoded: string;
  try {
    decoded = decodeURIComponent(raw);
  } catch {
    return null;
  }
  const candidate = decoded.trim().toUpperCase();
  if (!SYMBOL_REGEX.test(candidate)) {
    return null;
  }
  return candidate.replace(/\.NS$/, "");
}

function SectionSkeleton({
  heightClass = "h-44",
}: {
  heightClass?: string;
}) {
  return (
    <GlassCard className={`p-5 sm:p-6 ${heightClass}`} aria-busy="true">
      <div className="h-4 w-36 animate-pulse rounded bg-border/60 motion-reduce:animate-none" />
      <div className="mt-4 h-3.5 w-full animate-pulse rounded bg-border/40 motion-reduce:animate-none" />
      <div className="mt-2.5 h-3.5 w-4/5 animate-pulse rounded bg-border/40 motion-reduce:animate-none" />
      <div className="mt-2.5 h-3.5 w-2/3 animate-pulse rounded bg-border/35 motion-reduce:animate-none" />
    </GlassCard>
  );
}

async function WatchlistStarSlot({
  symbol,
  sector,
  close,
  dayChangePct,
  signal,
  confidence,
  riskRating,
}: {
  symbol: string;
  sector: string | null;
  close: number | null;
  dayChangePct: number | null;
  signal: string | null;
  confidence: number | null;
  riskRating: string | null;
}) {
  const user = await getCurrentUser();
  return (
    <div className="flex flex-wrap items-center gap-2">
      <WatchlistStar
        symbol={symbol}
        loggedIn={user !== null}
        sector={sector}
        close={close}
        dayChangePct={dayChangePct}
        signal={signal}
        confidence={confidence}
        riskRating={riskRating}
      />
      <SetAlertButton
        symbol={symbol}
        loggedIn={user !== null}
        lastClose={close}
      />
    </div>
  );
}

async function ChartSection({ symbol }: { symbol: string }) {
  const user = await getCurrentUser();
  return <PriceChartClient symbol={symbol} loggedIn={user !== null} />;
}

async function SignalSection({ symbol }: { symbol: string }) {
  const user = await getCurrentUser();
  if (user !== null) {
    return <SignalCardClient symbol={symbol} loggedIn />;
  }
  return (
    <SignalTeaser
      loginHref={`/login?next=${encodeURIComponent(`/stocks/${symbol}`)}`}
    />
  );
}

async function AnalysisSection({
  symbol,
  encoded,
}: {
  symbol: string;
  encoded: string;
}) {
  const [profile, user] = await Promise.all([
    getProfile(encoded),
    getCurrentUser(),
  ]);
  return (
    <AnalysisCard
      symbol={symbol}
      analysis={profile.analysis ?? null}
      loggedIn={user !== null}
      isPremium={user?.tier === "premium"}
    />
  );
}

async function NewsSection({
  symbol,
  encoded,
}: {
  symbol: string;
  encoded: string;
}) {
  const newsRes = await apiFetch<StockNewsResponse>(
    `/stocks/${encoded}/news?limit=20`,
    { revalidate: 60 }
  ).catch(() => null);
  return (
    <NewsFeed
      symbol={symbol}
      articles={newsRes?.articles ?? []}
      fetchedAtIso={new Date().toISOString()}
      error={newsRes === null}
    />
  );
}

async function FundamentalsSection({
  symbol,
  encoded,
}: {
  symbol: string;
  encoded: string;
}) {
  const [profile, listSnapshot] = await Promise.all([
    getProfile(encoded),
    getListSnapshot(),
  ]);
  const summary = listSnapshot?.stocks.find((item) => item.symbol === symbol);
  return (
    <FundamentalsCard
      fundamentals={profile.fundamentals ?? null}
      currentPrice={summary?.close ?? null}
    />
  );
}

async function SimilarSection({
  symbol,
  encoded,
}: {
  symbol: string;
  encoded: string;
}) {
  const similarData = await apiFetch<SimilarStocksResponse>(
    `/stocks/${encoded}/similar?limit=5`,
    { revalidate: 3600 }
  ).catch(() => null);
  return (
    <SimilarCompanies
      symbol={symbol}
      data={similarData}
      failed={similarData === null}
    />
  );
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ symbol: string }>;
}): Promise<Metadata> {
  const { symbol: rawSymbol } = await params;
  const symbol = parseSymbol(rawSymbol);
  if (!symbol) {
    return {
      title: "Stock Not Found",
    };
  }

  let sector: string | null = null;
  try {
    const profile = await apiFetch<StockProfileResponse>(
      `/stocks/${encodeURIComponent(symbol)}?days=1`,
      { revalidate: 60 }
    );
    sector = profile.sector ?? null;
  } catch {
    // Keep clean fallback metadata if API is temporarily unreachable or 404.
  }

  const description = sector
    ? `${symbol} (${sector}) candlestick price chart, moving averages, trading signal, fundamentals, and analysis on ARTHION.`
    : `${symbol} candlestick price chart, moving averages, trading signal, fundamentals, and analysis on ARTHION.`;

  return {
    title: `${symbol} — Stock Analysis`,
    description,
    openGraph: {
      title: `${symbol} | ARTHION`,
      description,
      url: `/stocks/${encodeURIComponent(symbol)}`,
    },
  };
}

export default async function StockDetailPage({
  params,
}: {
  params: Promise<{ symbol: string }>;
}) {
  const { symbol: rawSymbol } = await params;
  const symbol = parseSymbol(rawSymbol);
  if (!symbol) {
    notFound();
  }

  const encoded = encodeURIComponent(symbol);

  let profile: StockProfileResponse;
  let listSnapshot: StockListResponse | null = null;

  try {
    const [profileRes, listRes] = await Promise.all([
      getProfile(encoded),
      getListSnapshot(),
    ]);
    profile = profileRes;
    listSnapshot = listRes;
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      notFound();
    }
    throw err;
  }

  const summary = listSnapshot?.stocks.find((item) => item.symbol === profile.symbol);

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <StockHero
        symbol={profile.symbol}
        sector={profile.sector ?? null}
        lastClose={summary?.close ?? null}
        dayChangePct={summary?.day_change_pct ?? null}
        signal={summary?.signal ?? null}
        confidence={summary?.confidence ?? null}
        riskRating={summary?.risk_rating ?? null}
        asOfDate={summary?.as_of ?? null}
        actionSlot={
          <Suspense
            fallback={
              <div aria-hidden="true" className="flex items-center gap-2">
                <span className="inline-flex h-10 w-10 shrink-0 rounded-full border border-border/60 bg-background/40" />
                <span className="inline-flex h-10 w-24 shrink-0 rounded-full border border-border/60 bg-background/40" />
              </div>
            }
          >
            <WatchlistStarSlot
              symbol={profile.symbol}
              sector={profile.sector ?? null}
              close={summary?.close ?? null}
              dayChangePct={summary?.day_change_pct ?? null}
              signal={summary?.signal ?? null}
              confidence={summary?.confidence ?? null}
              riskRating={summary?.risk_rating ?? null}
            />
          </Suspense>
        }
      />

      <section aria-label="Price chart">
        <Suspense fallback={<PriceChartSkeleton />}>
          <ChartSection symbol={profile.symbol} />
        </Suspense>
      </section>

      <section aria-label="Trading signal">
        <Suspense fallback={<SectionSkeleton heightClass="h-44" />}>
          <SignalSection symbol={profile.symbol} />
        </Suspense>
      </section>

      <section aria-label="AI analysis">
        <Suspense fallback={<SectionSkeleton heightClass="h-48" />}>
          <AnalysisSection symbol={profile.symbol} encoded={encoded} />
        </Suspense>
      </section>

      <section aria-label="Recent news">
        <Suspense fallback={<SectionSkeleton heightClass="h-44" />}>
          <NewsSection symbol={profile.symbol} encoded={encoded} />
        </Suspense>
      </section>

      <section aria-label="Fundamentals">
        <Suspense fallback={<SectionSkeleton heightClass="h-40" />}>
          <FundamentalsSection symbol={profile.symbol} encoded={encoded} />
        </Suspense>
      </section>

      <section aria-label="Similar companies">
        <Suspense fallback={<SectionSkeleton heightClass="h-40" />}>
          <SimilarSection symbol={profile.symbol} encoded={encoded} />
        </Suspense>
      </section>

      <footer className="border-t border-border/60 pt-4 text-xs text-muted">
        {profile.disclaimer}
      </footer>
    </div>
  );
}
