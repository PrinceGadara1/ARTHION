import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Screener | StockX",
  description: "Filter NIFTY 50 stocks by signal, risk rating, sector, and confidence.",
};

export default function ScreenerPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-4">
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Screener</h1>
        <p className="text-sm text-muted">
          Multi-filter NIFTY 50 stock screener placeholder.
        </p>
      </div>
      <div className="rounded-xl border border-border bg-card p-6 text-sm text-muted shadow-sm">
        Screener table and filters will be implemented in the next session.
      </div>
    </div>
  );
}
