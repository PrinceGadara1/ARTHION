import { GlassCard } from "@/components/motion";

export default function NiftyLoading() {
  return (
    <div className="mx-auto max-w-7xl space-y-6" aria-busy="true" aria-label="Loading NIFTY forecast">
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <GlassCard className="h-[460px] animate-pulse p-6">
          <div className="h-3 w-40 rounded bg-border/60" />
          <div className="mt-4 h-14 w-36 rounded bg-border/60" />
          <div className="mx-auto mt-8 h-36 w-64 rounded-t-full bg-border/40" />
          <div className="mt-6 h-16 w-full rounded-xl bg-border/40" />
        </GlassCard>

        <div className="flex flex-col gap-4">
          <GlassCard className="h-[220px] animate-pulse p-5">
            <div className="h-3 w-36 rounded bg-border/60" />
            <div className="mt-4 space-y-3">
              <div className="h-5 w-full rounded bg-border/40" />
              <div className="h-5 w-5/6 rounded bg-border/40" />
              <div className="h-5 w-4/6 rounded bg-border/40" />
            </div>
          </GlassCard>
          <GlassCard className="h-[224px] animate-pulse p-5">
            <div className="h-3 w-24 rounded bg-border/60" />
            <div className="mt-4 space-y-2">
              <div className="h-4 w-full rounded bg-border/40" />
              <div className="h-4 w-11/12 rounded bg-border/40" />
              <div className="h-4 w-3/4 rounded bg-border/40" />
            </div>
          </GlassCard>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <GlassCard key={i} className="h-[168px] animate-pulse p-4">
            <div className="h-3 w-20 rounded bg-border/60" />
            <div className="mt-3 h-7 w-28 rounded bg-border/60" />
            <div className="mt-4 h-16 w-full rounded bg-border/40" />
          </GlassCard>
        ))}
      </div>

      <GlassCard className="h-[520px] animate-pulse p-4">
        <div className="h-4 w-36 rounded bg-border/60" />
        <div className="mt-4 h-[460px] w-full rounded bg-border/30" />
      </GlassCard>
    </div>
  );
}
