import { Lock } from "lucide-react";
import Link from "next/link";

import { GlassCard } from "@/components/motion/GlassCard";

interface SignalTeaserProps {
  loginHref: string;
}

/**
 * Pure server-safe blurred teaser shown to logged-out visitors so the guest
 * stock page ships zero SignalCard / zod / d3-scale JavaScript.
 */
export function SignalTeaser({ loginHref }: SignalTeaserProps) {
  return (
    <GlassCard className="relative overflow-hidden p-6">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold tracking-tight text-foreground">
          AI Signal &amp; Drivers
        </h2>
        <span className="inline-flex items-center gap-1 rounded-full border border-border/70 bg-background/50 px-2.5 py-0.5 font-mono text-[11px] uppercase tracking-wider text-muted">
          <Lock className="h-3 w-3" aria-hidden="true" />
          Members
        </span>
      </div>

      <div className="relative mt-5">
        <div
          aria-hidden="true"
          className="pointer-events-none select-none opacity-55 blur-[6px]"
        >
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
            <div className="space-y-4">
              <div className="flex items-center gap-5">
                <div className="flex h-[108px] w-[108px] shrink-0 items-center justify-center rounded-full border-8 border-positive/50">
                  <span className="font-mono text-xl font-semibold text-foreground">
                    72%
                  </span>
                </div>
                <div className="space-y-2">
                  <p className="font-display text-5xl leading-none text-positive">
                    BUY
                  </p>
                  <span className="inline-flex rounded-full border border-accent/35 bg-accent/10 px-2.5 py-0.5 text-xs text-accent">
                    Medium Risk
                  </span>
                </div>
              </div>
              <div className="space-y-2.5">
                <div className="h-2 w-full rounded-full bg-positive/50" />
                <div className="h-2 w-1/3 rounded-full bg-accent/50" />
                <div className="h-2 w-1/5 rounded-full bg-negative/50" />
              </div>
              <p className="text-sm text-muted">
                Momentum and institutional inflows support a constructive
                short-term outlook.
              </p>
            </div>
            <div className="space-y-4 pt-2">
              <div className="h-4 w-3/4 rounded bg-positive/40" />
              <div className="h-4 w-1/2 rounded bg-negative/40" />
              <div className="h-4 w-2/3 rounded bg-positive/40" />
              <div className="h-4 w-4/5 rounded bg-positive/60" />
            </div>
          </div>
        </div>

        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 rounded-xl bg-card/45 p-4 text-center">
          <p className="max-w-xs text-sm text-foreground/90">
            Unlock the calibrated BUY/HOLD/SELL signal, risk rating, and SHAP
            driver waterfall.
          </p>
          <Link
            href={loginHref}
            className="inline-flex items-center gap-2 rounded-full bg-accent px-5 py-2.5 text-sm font-medium text-accent-foreground shadow-sm transition-transform duration-150 hover:scale-[1.02] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            <Lock className="h-4 w-4" aria-hidden="true" />
            Log in to see the signal
          </Link>
        </div>
      </div>
    </GlassCard>
  );
}
