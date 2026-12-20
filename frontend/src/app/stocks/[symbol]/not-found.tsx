import { ArrowLeft, SearchX } from "lucide-react";
import Link from "next/link";

import { GlassCard } from "@/components/motion/GlassCard";

export default function StockNotFound() {
  return (
    <div className="mx-auto flex min-h-[60vh] max-w-lg items-center justify-center">
      <GlassCard className="w-full p-8 text-center">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-accent/35 bg-accent/10 text-accent">
          <SearchX className="h-6 w-6" aria-hidden="true" />
        </div>
        <h1 className="mt-5 font-display text-4xl tracking-tight text-foreground">
          Stock <span className="italic text-accent">not found</span>
        </h1>
        <p className="mt-2 text-sm text-muted">
          That ticker is not in the tracked NIFTY 50 universe, or the symbol format is invalid.
        </p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 rounded-full bg-accent px-4 py-2 text-sm font-semibold text-accent-foreground shadow-sm transition-opacity hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            <span>Back to Markets</span>
          </Link>
          <Link
            href="/screener"
            className="inline-flex items-center rounded-full border border-border/80 bg-card/60 px-4 py-2 text-sm font-medium text-foreground transition-colors hover:border-accent/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            Open Screener
          </Link>
        </div>
      </GlassCard>
    </div>
  );
}
