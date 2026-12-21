"use client";

import dynamic from "next/dynamic";

import { GlassCard } from "@/components/motion";
import type { components } from "@/types/api";

type NiftyMacroResponse = components["schemas"]["NiftyMacroResponse"];

function MacroSkeleton() {
  return (
    <div className="space-y-4" aria-hidden="true">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <GlassCard key={i} className="h-[168px] animate-pulse p-4">
            <div className="h-3 w-20 rounded bg-border/60" />
            <div className="mt-3 h-7 w-28 rounded bg-border/60" />
            <div className="mt-4 h-16 w-full rounded bg-border/40" />
          </GlassCard>
        ))}
      </div>
      <GlassCard className="h-[312px] animate-pulse p-5">
        <div className="h-4 w-36 rounded bg-border/60" />
        <div className="mt-4 h-56 w-full rounded bg-border/40" />
      </GlassCard>
    </div>
  );
}

const LazyMacroCharts = dynamic(() => import("./MacroCharts"), {
  ssr: false,
  loading: () => <MacroSkeleton />,
});

export function MacroSection({ macro }: { macro: NiftyMacroResponse | null }) {
  return (
    <section aria-labelledby="macro-factors-heading" className="space-y-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2
          id="macro-factors-heading"
          className="font-display text-2xl tracking-tight text-foreground"
        >
          Macro Factors &amp; Flows
        </h2>
        {macro?.as_of ? (
          <span className="font-mono text-xs text-muted">
            Latest session {macro.as_of}
          </span>
        ) : null}
      </div>

      {macro ? (
        <LazyMacroCharts macro={macro} />
      ) : (
        <GlassCard className="p-6 text-sm text-muted">
          Macro data unavailable
        </GlassCard>
      )}
    </section>
  );
}
