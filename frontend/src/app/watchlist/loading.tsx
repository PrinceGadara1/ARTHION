import { WatchlistSkeleton } from "@/components/watchlist/WatchlistView";

export default function WatchlistLoading() {
  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="space-y-2">
        <div className="h-3.5 w-32 animate-pulse rounded bg-border/50 motion-reduce:animate-none" />
        <div className="h-11 w-48 animate-pulse rounded-xl bg-border/60 motion-reduce:animate-none" />
        <div className="h-4 w-72 animate-pulse rounded bg-border/40 motion-reduce:animate-none" />
      </div>
      <WatchlistSkeleton />
    </div>
  );
}
