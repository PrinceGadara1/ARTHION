import type { Metadata } from "next";

import { MarketsView } from "@/components/markets/MarketsView";
import { apiFetch } from "@/lib/api";
import { getUser } from "@/lib/session";
import type { components } from "@/types/api";

type MarketOverviewResponse = components["schemas"]["MarketOverviewResponse"];

export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: { absolute: "ARTHION — Beyond Data. Into Intelligence." },
  description:
    "AI-powered equity research, quantitative analytics and predictive market intelligence. Live NIFTY 50 market overview, breadth, sectors, and movers.",
  openGraph: {
    title: "ARTHION — Beyond Data. Into Intelligence.",
    description:
      "AI-powered equity research, quantitative analytics and predictive market intelligence.",
    url: "/",
  },
};

const siteUrl = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

const websiteJsonLd = {
  "@context": "https://schema.org",
  "@type": "WebSite",
  name: "ARTHION",
  alternateName: "ARTHION — Beyond Data. Into Intelligence.",
  url: siteUrl,
  description:
    "AI-powered equity research, quantitative analytics and predictive market intelligence.",
};

const IST_ISO_DATE = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

export default async function MarketsPage() {
  const [initialData, user] = await Promise.all([
    apiFetch<MarketOverviewResponse>("/market/overview", { revalidate: 60 }),
    getUser(),
  ]);
  const todayIst = IST_ISO_DATE.format(new Date());

  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify(websiteJsonLd).replace(/</g, "\\u003c"),
        }}
      />
      <MarketsView
        initialData={initialData}
        loggedIn={user !== null}
        todayIst={todayIst}
      />
    </>
  );
}
