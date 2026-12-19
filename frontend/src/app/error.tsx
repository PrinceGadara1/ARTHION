"use client";

import { AlertTriangle, RotateCcw } from "lucide-react";

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="mx-auto max-w-2xl py-10">
      <div
        role="alert"
        className="rounded-xl border border-border bg-card p-6 shadow-sm"
      >
        <div className="flex items-start gap-3">
          <AlertTriangle
            className="mt-0.5 h-5 w-5 shrink-0 text-negative"
            aria-hidden="true"
          />
          <div className="space-y-2">
            <h1 className="text-lg font-semibold tracking-tight text-foreground">
              Unable to load market overview
            </h1>
            <p className="text-sm text-muted">
              {error.message || "The market data service could not be reached."}
            </p>
            {error.digest && (
              <p className="text-xs text-muted">Reference: {error.digest}</p>
            )}
            <button
              type="button"
              onClick={reset}
              className="mt-2 inline-flex items-center gap-1.5 rounded-lg border border-border bg-background px-3.5 py-2 text-sm font-medium text-foreground transition-colors hover:bg-card focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              Try again
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
