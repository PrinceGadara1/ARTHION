import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { BarChart3, Newspaper, Sparkles, Users } from "lucide-react";

import { GlassCard } from "@/components/motion/GlassCard";
import { Reveal } from "@/components/motion/Reveal";
import { PriceChartClient } from "@/components/stock/PriceChartClient";
import { StockHero } from "@/components/stock/StockHero";
import { ApiError, apiFetch } from "@/lib/api";
import { getUser } from "@/lib/session";
import type { components } from "@/types/api";

type StockProfileResponse = components["schemas"]["StockProfileResponse"];
type StockOHLCVResponse = components["schemas"]["StockOHLCVResponse"];
type StockListResponse = components["schemas"]["StockListResponse"];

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
  let loggedIn = false;

  try {
    const [profileRes, ohlcvRes, listRes, user] = await Promise.all([
      apiFetch<StockProfileResponse>(`/stocks/${encoded}`, { revalidate: 60 }),
      apiFetch<StockOHLCVResponse>(`/stocks/${encoded}/ohlcv?days=750`, {
        revalidate: 60,
      }),
      apiFetch<StockListResponse>("/stocks", { revalidate: 60 }).catch(
        () => null
      ),
      getUser().catch(() => null),
    ]);
    profile = profileRes;
    ohlcv = ohlcvRes;
    listSnapshot = listRes;
    loggedIn = user !== null;
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) {
      notFound();
    }
    throw err;
  }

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

      <Reveal inView delay={0.05}>
        <section
          aria-label="Stock research sections"
          className="grid gap-4 md:grid-cols-2"
        >
          <PlaceholderCard
            icon={<BarChart3 className="h-4 w-4 text-accent" aria-hidden="true" />}
            title="Fundamentals"
            description="Valuation ratios, ROE, debt-to-equity, revenue growth, and 52-week range position."
          />
          <PlaceholderCard
            icon={<Sparkles className="h-4 w-4 text-accent" aria-hidden="true" />}
            title="AI Analysis"
            description="Grounded research brief citing verified macro context, company news, and key risks."
          />
          <PlaceholderCard
            icon={<Newspaper className="h-4 w-4 text-accent" aria-hidden="true" />}
            title="Recent News"
            description="Sentiment-scored headlines and summaries linked to this ticker."
          />
          <PlaceholderCard
            icon={<Users className="h-4 w-4 text-accent" aria-hidden="true" />}
            title="Similar Companies"
            description="NIFTY 50 peers ranked by 1-year daily-return correlation and sector alignment."
          />
        </section>
      </Reveal>

      <footer className="border-t border-border/60 pt-4 text-xs text-muted">
        {profile.disclaimer}
      </footer>
    </div>
  );
}

function PlaceholderCard({
  icon,
  title,
  description,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <GlassCard className="p-5">
      <div className="flex items-center gap-2">
        {icon}
        <h2 className="text-sm font-semibold tracking-tight text-foreground">
          {title}
        </h2>
      </div>
      <p className="mt-2 text-sm text-muted">{description}</p>
      <p className="mt-4 inline-flex items-center rounded-full border border-border/70 bg-background/50 px-2.5 py-0.5 font-mono text-[11px] uppercase tracking-wider text-muted">
        Coming next
      </p>
    </GlassCard>
  );
}
