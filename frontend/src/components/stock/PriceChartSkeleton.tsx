import { GlassCard } from "@/components/motion/GlassCard";

export function PriceChartSkeleton() {
  return (
    <GlassCard className="p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {["1M", "3M", "6M", "1Y", "ALL"].map((label) => (
            <div
              key={label}
              className="h-7 w-10 animate-pulse rounded-full bg-border/60 motion-reduce:animate-none"
            />
          ))}
        </div>
        <div className="flex items-center gap-2">
          {["MA20", "MA50", "MA200"].map((label) => (
            <div
              key={label}
              className="h-7 w-16 animate-pulse rounded-full bg-border/60 motion-reduce:animate-none"
            />
          ))}
        </div>
      </div>

      <div className="mt-3 h-9 animate-pulse rounded-xl bg-border/40 motion-reduce:animate-none" />
      <div className="mt-3 h-[540px] w-full animate-pulse rounded-xl bg-border/35 motion-reduce:animate-none sm:h-[600px]" />
    </GlassCard>
  );
}
