export default function Loading() {
  return (
    <div
      className="mx-auto max-w-6xl animate-pulse space-y-6"
      aria-busy="true"
      aria-label="Loading market overview"
    >
      <div className="space-y-2">
        <div className="h-7 w-32 rounded-md bg-border" />
        <div className="h-4 w-72 max-w-full rounded-md bg-border" />
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        {[0, 1].map((key) => (
          <div
            key={key}
            className="rounded-xl border border-border bg-card p-5 shadow-sm"
          >
            <div className="h-4 w-24 rounded bg-border" />
            <div className="mt-3 h-8 w-36 rounded bg-border" />
            <div className="mt-2 h-4 w-28 rounded bg-border" />
            <div className="mt-3 h-3 w-40 rounded bg-border" />
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <div className="h-4 w-32 rounded bg-border" />
        <div className="mt-3 h-3 w-full rounded-full bg-border" />
        <div className="mt-3 grid grid-cols-3 gap-3">
          {[0, 1, 2].map((key) => (
            <div key={key} className="h-8 rounded bg-border" />
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-border bg-card p-5 shadow-sm">
        <div className="h-4 w-32 rounded bg-border" />
        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4">
          {Array.from({ length: 8 }, (_, idx) => (
            <div key={idx} className="h-20 rounded-lg bg-border" />
          ))}
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {[0, 1].map((key) => (
          <div
            key={key}
            className="rounded-xl border border-border bg-card p-5 shadow-sm"
          >
            <div className="h-4 w-28 rounded bg-border" />
            <div className="mt-4 space-y-3">
              {Array.from({ length: 5 }, (_, idx) => (
                <div key={idx} className="h-6 rounded bg-border" />
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
