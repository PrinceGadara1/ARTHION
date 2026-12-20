"use client";

import dynamic from "next/dynamic";

import { GlassCard } from "@/components/motion/GlassCard";

const LazySignalCard = dynamic(
  () => import("@/components/stock/SignalCard").then((mod) => mod.SignalCard),
  {
    ssr: false,
    loading: () => (
      <GlassCard
        className="h-[340px] p-6"
        aria-busy="true"
        aria-label="Loading signal"
      >
        <div className="h-5 w-32 animate-pulse rounded bg-foreground/10" />
      </GlassCard>
    ),
  }
);

export function SignalCardClient({
  symbol,
  loggedIn,
}: {
  symbol: string;
  loggedIn: boolean;
}) {
  return <LazySignalCard symbol={symbol} loggedIn={loggedIn} />;
}
