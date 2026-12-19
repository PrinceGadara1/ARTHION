import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "NIFTY Prediction | StockX",
  description: "Next-day NIFTY 50 index direction forecast and key drivers.",
};

export default function NiftyPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-4">
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">NIFTY Prediction</h1>
        <p className="text-sm text-muted">
          Pre-market NIFTY 50 direction forecast and macro drivers placeholder.
        </p>
      </div>
      <div className="rounded-xl border border-border bg-card p-6 text-sm text-muted shadow-sm">
        Daily NIFTY probability card, drivers, and narrative will be rendered here.
      </div>
    </div>
  );
}
