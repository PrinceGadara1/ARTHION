import { GlassCard } from "@/components/motion/GlassCard";
import { PriceChartSkeleton } from "@/components/stock/PriceChartSkeleton";

export default function StockLoading() {
  return (
    <div className="mx-auto max-w-6xl space-y-6" aria-busy="true">
      <div className="space-y-3">
        <div className="h-4 w-28 animate-pulse rounded-full bg-border/50 motion-reduce:animate-none" />
        <GlassCard className="p-5 sm:p-6">
          <div className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
            <div className="space-y-3">
              <div className="flex items-center gap-3">
                <div className="h-12 w-44 animate-pulse rounded-xl bg-border/60 motion-reduce:animate-none" />
                <div className="h-6 w-20 animate-pulse rounded-full bg-border/50 motion-reduce:animate-none" />
              </div>
              <div className="flex items-center gap-2">
                <div className="h-6 w-24 animate-pulse rounded-full bg-border/50 motion-reduce:animate-none" />
                <div className="h-6 w-24 animate-pulse rounded-full bg-border/50 motion-reduce:animate-none" />
              </div>
            </div>
            <div className="flex flex-col items-start gap-2 sm:items-end">
              <div className="h-10 w-36 animate-pulse rounded-xl bg-border/60 motion-reduce:animate-none" />
              <div className="h-5 w-28 animate-pulse rounded-full bg-border/50 motion-reduce:animate-none" />
            </div>
          </div>
        </GlassCard>
      </div>

      <PriceChartSkeleton />

      <div className="grid gap-4 md:grid-cols-2">
        {[0, 1, 2, 3].map((idx) => (
          <GlassCard key={idx} className="p-5">
            <div className="h-4 w-32 animate-pulse rounded bg-border/60 motion-reduce:animate-none" />
            <div className="mt-3 h-4 w-full animate-pulse rounded bg-border/40 motion-reduce:animate-none" />
            <div className="mt-2 h-4 w-2/3 animate-pulse rounded bg-border/40 motion-reduce:animate-none" />
          </GlassCard>
        ))}
      </div>
    </div>
  );
}
