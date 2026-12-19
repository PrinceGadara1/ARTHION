export default function Loading() {
  return (
    <div
      aria-busy="true"
      aria-label="Loading content"
      className="mx-auto max-w-5xl animate-pulse space-y-6"
    >
      <div className="space-y-2">
        <div className="h-7 w-48 rounded-md bg-border" />
        <div className="h-4 w-72 rounded-md bg-border/70" />
      </div>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div className="h-28 rounded-xl border border-border bg-card" />
        <div className="h-28 rounded-xl border border-border bg-card" />
        <div className="h-28 rounded-xl border border-border bg-card sm:col-span-2 lg:col-span-1" />
      </div>
    </div>
  );
}
