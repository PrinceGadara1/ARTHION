import type { Metadata } from "next";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  ServerCrash,
  XCircle,
} from "lucide-react";

import { ApiError, apiFetch } from "@/lib/api";
import type { components } from "@/types/api";

type HealthResponse = components["schemas"]["HealthResponse"];

export const metadata: Metadata = {
  title: "System Status | StockX",
  description: "Live health check for FastAPI and backing data stores.",
};

export const dynamic = "force-dynamic";

const SERVICE_KEYS = [
  { key: "postgres", label: "PostgreSQL / TimescaleDB" },
  { key: "mongodb", label: "MongoDB" },
  { key: "redis", label: "Redis" },
] as const;

export default async function StatusPage() {
  let health: HealthResponse | null = null;
  let error: ApiError | null = null;

  try {
    health = await apiFetch<HealthResponse>("/health");
  } catch (err) {
    error =
      err instanceof ApiError
        ? err
        : new ApiError(500, "Unexpected error while checking API health");
  }

  return (
    <div className="mx-auto max-w-2xl">
      <div className="mb-8 flex items-center gap-3">
        <Database className="h-7 w-7 text-accent" aria-hidden="true" />
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">StockX API Health</h1>
          <p className="text-sm text-muted">
            Server-rendered smoke check via Next.js → FastAPI <code>GET /health</code>
          </p>
        </div>
      </div>

      {error ? (
        <section
          role="alert"
          className="rounded-xl border border-negative/40 bg-negative/10 p-6 shadow-sm"
        >
          <div className="flex items-start gap-3">
            <ServerCrash
              className="mt-0.5 h-6 w-6 shrink-0 text-negative"
              aria-hidden="true"
            />
            <div>
              <h2 className="text-base font-semibold text-negative">
                Backend unavailable (HTTP {error.status})
              </h2>
              <p className="mt-1 text-sm text-foreground">{error.message}</p>
              <p className="mt-3 text-xs text-muted">
                Confirm FastAPI is running and <code>API_BASE_URL</code> is configured in{" "}
                <code>frontend/.env.local</code>.
              </p>
            </div>
          </div>
        </section>
      ) : (
        <section className="space-y-4">
          <div
            className={`flex items-center justify-between rounded-xl border px-5 py-4 shadow-sm ${
              health?.status === "ok"
                ? "border-positive/40 bg-positive/10"
                : "border-amber-500/40 bg-amber-500/10"
            }`}
          >
            <div className="flex items-center gap-2.5">
              {health?.status === "ok" ? (
                <CheckCircle2 className="h-5 w-5 text-positive" aria-hidden="true" />
              ) : (
                <AlertTriangle
                  className="h-5 w-5 text-amber-600 dark:text-amber-400"
                  aria-hidden="true"
                />
              )}
              <span className="font-medium">Overall API Status</span>
            </div>
            <span
              className={`rounded-full px-3 py-0.5 text-xs font-semibold uppercase tracking-wide ${
                health?.status === "ok"
                  ? "bg-positive text-white dark:text-slate-950"
                  : "bg-amber-600 text-white"
              }`}
            >
              {health?.status ?? "unknown"}
            </span>
          </div>

          <div className="divide-y divide-border rounded-xl border border-border bg-card shadow-sm">
            {SERVICE_KEYS.map(({ key, label }) => {
              const svc = health?.services[key];
              const isUp = svc?.status === "up";
              const errorDetail =
                svc?.details && typeof svc.details.error === "string"
                  ? svc.details.error
                  : null;

              return (
                <div
                  key={key}
                  className="flex items-start justify-between gap-4 px-5 py-4"
                >
                  <div className="min-w-0">
                    <p className="font-medium">{label}</p>
                    <p className="text-xs text-muted">{key}</p>
                    {!isUp && errorDetail && (
                      <p className="mt-1 break-words text-xs text-negative">
                        {errorDetail}
                      </p>
                    )}
                  </div>
                  <span
                    className={`inline-flex shrink-0 items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
                      isUp
                        ? "bg-positive/15 text-positive"
                        : "bg-negative/15 text-negative"
                    }`}
                  >
                    {isUp ? (
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    ) : (
                      <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    {svc?.status ?? "down"}
                  </span>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
