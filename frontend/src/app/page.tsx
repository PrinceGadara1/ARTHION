import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "Markets | StockX",
  description: "Live NIFTY 50 market overview, prices, and daily movers.",
};

export default function MarketsPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Markets</h1>
        <p className="text-sm text-muted">
          NIFTY 50 market overview and live quotes will live here.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div className="rounded-xl border border-border bg-card p-5 shadow-sm">
          <p className="text-xs font-medium uppercase tracking-wide text-muted">
            Theme Check (Positive)
          </p>
          <p className="mt-2 text-2xl font-semibold text-positive">+1.42%</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-5 shadow-sm">
          <p className="text-xs font-medium uppercase tracking-wide text-muted">
            Theme Check (Negative)
          </p>
          <p className="mt-2 text-2xl font-semibold text-negative">-0.85%</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-5 shadow-sm sm:col-span-2 lg:col-span-1">
          <p className="text-xs font-medium uppercase tracking-wide text-muted">
            System Diagnostics
          </p>
          <p className="mt-2 text-sm text-muted">
            Backend health smoke check moved to{" "}
            <Link href="/status" className="font-medium text-accent hover:underline">
              /status
            </Link>
            .
          </p>
        </div>
      </div>
    </div>
  );
}
