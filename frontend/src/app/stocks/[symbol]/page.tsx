import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { AnalysisCard } from "@/components/stock/AnalysisCard";
import { FundamentalsCard } from "@/components/stock/FundamentalsCard";
import { NewsFeed } from "@/components/stock/NewsFeed";
import { PriceChartClient } from "@/components/stock/PriceChartClient";
import { SignalCardClient } from "@/components/stock/SignalCardClient";
import { SignalTeaser } from "@/components/stock/SignalTeaser";
import { SimilarCompanies } from "@/components/stock/SimilarCompanies";
import { StockHero } from "@/components/stock/StockHero";
import { ApiError, apiFetch } from "@/lib/api";
import { getUser } from "@/lib/session";
import type { components } from "@/types/api";

type StockProfileResponse = components["schemas"]["StockProfileResponse"];
type StockOHLCVResponse = components["schemas"]["StockOHLCVResponse"];
type StockListResponse = components["schemas"]["StockListResponse"];
type StockNewsResponse = components["schemas"]["StockNewsResponse"];
type SimilarStocksResponse = components["schemas"]["SimilarStocksResponse"];

export const dynamic = "force-dynamic";

const SYMBOL_REGEX = /^[A-Z0-9&-]{1,20}(?:\.NS)?$/;

const IST_DATE_FMT = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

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

function deriveDayChange(bars: StockOHLCVResponse["bars"]): {
  lastClose: number | null;
  dayChangePct: number | null;
  asOfDate: string | null;
} {
  const valid = bars.filter(
    (b) => b.close !== null && b.close !== undefined && Number.isFinite(b.close)
  );
  if (valid.length === 0) {
    return { lastClose: null, dayChangePct: null, asOfDate: null };
  }
  const last = valid[valid.length - 1];
  const lastClose = last.close as number;
  const parsedTs = new Date(last.timestamp);
  const asOfDate = Number.isNaN(parsedTs.getTime())
    ? null
    : IST_DATE_FMT.format(parsedTs);

  if (valid.length < 2) {
    return { lastClose, dayChangePct: null, asOfDate };
  }
  const prevClose = valid[valid.length - 2].close as number;
  const dayChangePct =
    prevClose !== 0 ? ((lastClose - prevClose) / prevClose) * 100 : null;
  return { lastClose, dayChangePct, asOfDate };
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
    ? `${symbol} (${sector}) candlestick price chart, moving averages, trading signal, fundamentals, and analysis on StockX.`
    : `${symbol} candlestick price chart, moving averages, trading signal, fundamentals, and analysis on StockX.`;

  return {
    title: `${symbol} — Stock Analysis`,
    description,
    openGraph: {
      title: `${symbol} | StockX`,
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
  let ohlcv: StockOHLCVResponse;
  let listSnapshot: StockListResponse | null = null;
  let newsArticles: StockNewsResponse["articles"] = [];
  let newsError = false;
  let similarData: SimilarStocksResponse | null = null;
  let similarFailed = false;
  let loggedIn = false;
  let isPremium = false;

  try {
    const [profileRes, ohlcvRes, listRes, newsRes, similarRes, user] =
      await Promise.all([
        apiFetch<StockProfileResponse>(`/stocks/${encoded}`, { revalidate: 60 }),
        apiFetch<StockOHLCVResponse>(`/stocks/${encoded}/ohlcv?days=750`, {
          revalidate: 60,
        }),
        apiFetch<StockListResponse>("/stocks", { revalidate: 60 }).catch(
          () => null
        ),
        apiFetch<StockNewsResponse>(`/stocks/${encoded}/news?limit=20`, {
          revalidate: 60,
        }).catch(() => null),
        apiFetch<SimilarStocksResponse>(`/stocks/${encoded}/similar?limit=5`, {
          revalidate: 3600,
        }).catch(() => null),
        getUser().catch(() => null),
      ]);
    profile = profileRes;
    ohlcv = ohlcvRes;
    listSnapshot = listRes;
    if (newsRes) {
      newsArticles = newsRes.articles ?? [];
    } else {
      newsError = true;
    }
    if (similarRes) {
      similarData = similarRes;
    } else {
      similarFailed = true;
    }
    loggedIn = user !== null;
    isPremium = user?.tier === "premium";
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      notFound();
    }
    throw err;
  }
  const fetchedAtIso = new Date().toISOString();

  const summary = listSnapshot?.stocks.find((item) => item.symbol === profile.symbol);
  const derived = deriveDayChange(ohlcv.bars);
  const lastClose = summary?.close ?? derived.lastClose;
  const dayChangePct = summary?.day_change_pct ?? derived.dayChangePct;
  const asOfDate = summary?.as_of ?? derived.asOfDate;

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <StockHero
        symbol={profile.symbol}
        sector={profile.sector ?? null}
        lastClose={lastClose}
        dayChangePct={dayChangePct}
        signal={summary?.signal ?? null}
        confidence={summary?.confidence ?? null}
        riskRating={summary?.risk_rating ?? null}
        asOfDate={asOfDate}
      />

      <section aria-label="Price chart">
        <PriceChartClient
          bars={ohlcv.bars}
          symbol={profile.symbol}
          loggedIn={loggedIn}
        />
      </section>

      <section aria-label="Trading signal">
        {loggedIn ? (
          <SignalCardClient symbol={profile.symbol} loggedIn={loggedIn} />
        ) : (
          <SignalTeaser
            loginHref={`/login?next=${encodeURIComponent(`/stocks/${profile.symbol}`)}`}
          />
        )}
      </section>

      <section aria-label="AI analysis">
        <AnalysisCard
          symbol={profile.symbol}
          analysis={profile.analysis ?? null}
          loggedIn={loggedIn}
          isPremium={isPremium}
        />
      </section>

      <section aria-label="Recent news">
        <NewsFeed
          symbol={profile.symbol}
          articles={newsArticles}
          fetchedAtIso={fetchedAtIso}
          error={newsError}
        />
      </section>

      <section aria-label="Fundamentals">
        <FundamentalsCard
          fundamentals={profile.fundamentals ?? null}
          currentPrice={lastClose}
        />
      </section>

      <section aria-label="Similar companies">
        <SimilarCompanies
          symbol={profile.symbol}
          data={similarData}
          failed={similarFailed}
        />
      </section>

      <footer className="border-t border-border/60 pt-4 text-xs text-muted">
        {profile.disclaimer}
      </footer>
    </div>
  );
}
