"use client";

import { AlertTriangle } from "lucide-react";

interface ErrorBoundaryProps {
  error: Error & { digest?: string };
  reset: () => void;
}

export default function ErrorBoundary({ error, reset }: ErrorBoundaryProps) {
  return (
    <div
      role="alert"
      className="mx-auto max-w-xl rounded-xl border border-negative/40 bg-negative/10 p-6 shadow-sm"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle
          className="mt-0.5 h-5 w-5 shrink-0 text-negative"
          aria-hidden="true"
        />
        <div className="space-y-2">
          <h2 className="text-base font-semibold text-negative">
            Something went wrong
          </h2>
          <p className="text-sm text-foreground">
            {error.message || "An unexpected error occurred while loading this page."}
          </p>
          <button
            type="button"
            onClick={() => reset()}
            className="mt-2 rounded-lg bg-accent px-3 py-1.5 text-xs font-medium text-white transition hover:opacity-90"
          >
            Try again
          </button>
        </div>
      </div>
    </div>
  );
}
