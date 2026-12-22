import type { Metadata } from "next";

import { WatchlistView } from "@/components/watchlist/WatchlistView";
import type { AlertsListResponse } from "@/lib/alerts/cache";
import { apiFetch } from "@/lib/api";
import { requireUser, withAuthRetry } from "@/lib/session";
import type { components } from "@/types/api";

type WatchlistQuotesResponse = components["schemas"]["WatchlistQuotesResponse"];

export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "Watchlist",
  description:
    "Your saved NIFTY 50 watchlist with latest prices, daily changes, trading signals, risk ratings, and price alerts.",
};

export default async function WatchlistPage() {
  await requireUser("/watchlist");

  let initialData: WatchlistQuotesResponse | undefined;
  let initialAlerts: AlertsListResponse | undefined;
  try {
    // Share a single withAuthRetry so watchlist and alerts never race on single-use refresh tokens.
    const res = await withAuthRetry(async (accessToken) => {
      const headers = { Authorization: `Bearer ${accessToken}` };
      const [watchlist, alerts] = await Promise.all([
        apiFetch<WatchlistQuotesResponse>("/watchlist/quotes", { headers }),
        apiFetch<AlertsListResponse>("/alerts", { headers }).catch(
          () => undefined
        ),
      ]);
      return { watchlist, alerts };
    });
    if (res) {
      initialData = res.watchlist;
      initialAlerts = res.alerts;
    }
  } catch {
    // Client queries will surface error states and retry cleanly.
  }

  return (
    <WatchlistView initialData={initialData} initialAlerts={initialAlerts} />
  );
}
