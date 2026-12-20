"use client";

import { useQuery } from "@tanstack/react-query";
import {
  AlertCircle,
  ChevronDown,
  Crown,
  ExternalLink,
  Lock,
  Sparkles,
} from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { GlassCard } from "@/components/motion/GlassCard";
import { formatIstDateTime } from "@/lib/relative-time";
import type { components } from "@/types/api";

type StockAnalysisSummary = components["schemas"]["StockAnalysisSummary"];
type AnalysisGenerateResponse = components["schemas"]["AnalysisGenerateResponse"];
type AnalysisTaskStatusResponse =
  components["schemas"]["AnalysisTaskStatusResponse"];

interface AnalysisCardProps {
  symbol: string;
  analysis: StockAnalysisSummary | null | undefined;
  loggedIn: boolean;
  isPremium: boolean;
}

class AnalysisHttpError extends Error {
  public readonly status: number;
  public readonly retryAfter: string | null;

  constructor(status: number, message: string, retryAfter: string | null = null) {
    super(message);
    this.name = "AnalysisHttpError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

interface CitationItem {
  key: string;
  title: string;
  url: string | null;
  source: string | null;
}

const MAX_POLL_MS = 3 * 60 * 1000;
const POLL_INTERVAL_MS = 3_000;
const EASE = [0.22, 1, 0.36, 1] as const;

const IST_RESET_FMT = new Intl.DateTimeFormat("en-IN", {
  timeZone: "Asia/Kolkata",
  hour: "numeric",
  minute: "2-digit",
  hour12: true,
});

function safeHttpUrl(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.toString();
    }
  } catch {
    return null;
  }
  return null;
}

function normalizeKeyRisks(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const risks: string[] = [];
  for (const item of raw) {
    if (typeof item === "string" && item.trim().length > 0) {
      risks.push(item.trim());
    }
  }
  return risks;
}

function normalizeCitations(raw: unknown): CitationItem[] {
  const out: CitationItem[] = [];
  if (!raw) return out;

  const pushEntry = (key: string, entry: unknown) => {
    if (typeof entry === "string") {
      const url = safeHttpUrl(entry);
      out.push({
        key,
        title: url ? url : entry.trim(),
        url,
        source: null,
      });
      return;
    }
    if (typeof entry === "object" && entry !== null) {
      const obj = entry as Record<string, unknown>;
      const url = safeHttpUrl(obj.url ?? key);
      const rawTitle =
        typeof obj.headline === "string" && obj.headline.trim()
          ? obj.headline.trim()
          : typeof obj.title === "string" && obj.title.trim()
            ? obj.title.trim()
            : url ?? key;
      const source =
        typeof obj.source === "string" && obj.source.trim()
          ? obj.source.trim()
          : null;
      out.push({ key, title: rawTitle, url, source });
    }
  };

  if (Array.isArray(raw)) {
    raw.forEach((entry, idx) => pushEntry(`cite-${idx}`, entry));
  } else if (typeof raw === "object") {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      pushEntry(k, v);
    }
  }

  return out;
}

function stanceClasses(stance: string | null | undefined): string {
  const upper = (stance ?? "").trim().toUpperCase();
  if (upper === "BUY" || upper === "BULLISH") {
    return "border-positive/35 bg-positive/10 text-positive";
  }
  if (upper === "SELL" || upper === "BEARISH") {
    return "border-negative/35 bg-negative/10 text-negative";
  }
  if (upper === "HOLD" || upper === "NEUTRAL") {
    return "border-accent/40 bg-accent/10 text-accent";
  }
  return "border-border/70 bg-background/50 text-muted";
}

function formatRetryLabel(retryAfter: string | null): string {
  if (retryAfter) {
    const trimmed = retryAfter.trim();
    if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
      const seconds = Number(trimmed);
      if (Number.isFinite(seconds) && seconds >= 0) {
        return `try again after ${IST_RESET_FMT.format(new Date(Date.now() + seconds * 1000))} IST`;
      }
    } else {
      const parsed = Date.parse(trimmed);
      if (!Number.isNaN(parsed)) {
        return `try again after ${IST_RESET_FMT.format(new Date(parsed))} IST`;
      }
    }
  }
  return "try again later (5 analyses/hour limit)";
}

function ThinkingDots() {
  const prefersReduced = useReducedMotion();
  return (
    <span className="inline-flex items-center gap-1" aria-hidden="true">
      {[0, 1, 2].map((i) =>
        prefersReduced ? (
          <span key={i} className="h-1.5 w-1.5 rounded-full bg-accent" />
        ) : (
          <m.span
            key={i}
            className="h-1.5 w-1.5 rounded-full bg-accent"
            initial={{ opacity: 0.3, scale: 0.85 }}
            animate={{ opacity: [0.3, 1, 0.3], scale: [0.85, 1.15, 0.85] }}
            transition={{
              duration: 1.1,
              repeat: Infinity,
              delay: i * 0.18,
              ease: "easeInOut",
            }}
          />
        )
      )}
    </span>
  );
}

async function requestGenerate(symbol: string): Promise<AnalysisGenerateResponse> {
  const response = await fetch("/api/analysis/generate", {
    method: "POST",
    credentials: "same-origin",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ symbol }),
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { error?: unknown };
      if (typeof body?.error === "string" && body.error.trim().length > 0) {
        message = body.error;
      }
    } catch {
      // Keep status fallback when response is not JSON.
    }
    throw new AnalysisHttpError(
      response.status,
      message,
      response.headers.get("retry-after")
    );
  }

  return (await response.json()) as AnalysisGenerateResponse;
}

async function fetchStatus(taskId: string): Promise<AnalysisTaskStatusResponse> {
  const response = await fetch(
    `/api/analysis/status/${encodeURIComponent(taskId)}`,
    {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
      cache: "no-store",
    }
  );

  if (!response.ok) {
    let message = `Status check failed (${response.status})`;
    try {
      const body = (await response.json()) as { error?: unknown };
      if (typeof body?.error === "string" && body.error.trim().length > 0) {
        message = body.error;
      }
    } catch {
      // Keep status fallback.
    }
    throw new AnalysisHttpError(
      response.status,
      message,
      response.headers.get("retry-after")
    );
  }

  return (await response.json()) as AnalysisTaskStatusResponse;
}

function AnalysisParagraph({
  heading,
  body,
  index,
}: {
  heading: string;
  body: string;
  index: number;
}) {
  const prefersReduced = useReducedMotion();

  if (prefersReduced) {
    return (
      <section className="space-y-1.5">
        <h3 className="text-xs font-medium uppercase tracking-wider text-muted">
          {heading}
        </h3>
        <p className="whitespace-pre-line text-sm leading-relaxed text-foreground/90">
          {body}
        </p>
      </section>
    );
  }

  return (
    <m.section
      className="space-y-1.5"
      initial={{ opacity: 0, y: 10 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={{ duration: 0.42, delay: index * 0.08, ease: EASE }}
    >
      <h3 className="text-xs font-medium uppercase tracking-wider text-muted">
        {heading}
      </h3>
      <p className="whitespace-pre-line text-sm leading-relaxed text-foreground/90">
        {body}
      </p>
    </m.section>
  );
}

export function AnalysisCard({
  symbol,
  analysis,
  loggedIn,
  isPremium,
}: AnalysisCardProps) {
  const router = useRouter();
  const [taskId, setTaskId] = useState<string | null>(null);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [timedOut, setTimedOut] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const refreshedTaskRef = useRef<string | null>(null);

  const hasValidAnalysis = Boolean(analysis && analysis.status === "ok");

  useEffect(() => {
    if (!taskId || startedAt === null) {
      return;
    }
    const elapsed = Date.now() - startedAt;
    const remaining = Math.max(0, MAX_POLL_MS - elapsed);
    const id = window.setTimeout(() => {
      setTimedOut(true);
    }, remaining);
    return () => window.clearTimeout(id);
  }, [taskId, startedAt]);

  const statusQuery = useQuery<AnalysisTaskStatusResponse, AnalysisHttpError>({
    queryKey: ["analysis-status", symbol, taskId],
    queryFn: () => fetchStatus(taskId as string),
    enabled: Boolean(taskId) && !timedOut,
    retry: (count, err) =>
      !(
        err instanceof AnalysisHttpError &&
        (err.status === 401 || err.status === 403 || err.status === 429)
      ) && count < 2,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === "done" || status === "failed" || timedOut) {
        return false;
      }
      if (startedAt !== null && Date.now() - startedAt >= MAX_POLL_MS) {
        return false;
      }
      return POLL_INTERVAL_MS;
    },
  });

  useEffect(() => {
    const taskStatus = statusQuery.data?.status;
    if (
      taskId &&
      taskStatus === "done" &&
      refreshedTaskRef.current !== taskId
    ) {
      refreshedTaskRef.current = taskId;
      router.refresh();
    }
  }, [taskId, statusQuery.data?.status, router]);

  const keyRisks = useMemo(
    () => normalizeKeyRisks(analysis?.key_risks),
    [analysis?.key_risks]
  );
  const citations = useMemo(
    () => normalizeCitations(analysis?.cited_articles),
    [analysis?.cited_articles]
  );

  async function handleGenerate() {
    setSubmitting(true);
    setActionError(null);
    setTimedOut(false);
    refreshedTaskRef.current = null;
    try {
      const res = await requestGenerate(symbol);
      setTaskId(res.task_id);
      setStartedAt(Date.now());
    } catch (err) {
      if (err instanceof AnalysisHttpError) {
        if (err.status === 403) {
          setActionError("Premium required to generate on-demand AI analysis.");
        } else if (err.status === 429) {
          setActionError(
            `Generation limit reached — ${formatRetryLabel(err.retryAfter)}.`
          );
        } else if (err.status === 401) {
          setActionError("Session expired. Please log in again.");
        } else {
          setActionError(err.message);
        }
      } else {
        setActionError("Could not start AI analysis generation.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  if (hasValidAnalysis && analysis) {
    const sections = [
      { heading: "Macro context", body: analysis.macro_context },
      { heading: "Company developments", body: analysis.company_developments },
      { heading: "Risk-adjusted view", body: analysis.risk_adjusted_view },
    ].filter(
      (s): s is { heading: string; body: string } =>
        typeof s.body === "string" && s.body.trim().length > 0
    );

    const stanceLabel = (analysis.stance ?? "").trim().toUpperCase();
    const hasConfidence =
      analysis.confidence_pct !== null &&
      analysis.confidence_pct !== undefined &&
      Number.isFinite(analysis.confidence_pct);
    const createdLabel = formatIstDateTime(analysis.created_at);

    return (
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-accent" aria-hidden="true" />
            <h2 className="text-sm font-semibold tracking-tight text-foreground">
              AI Analysis
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {stanceLabel && (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${stanceClasses(
                  stanceLabel
                )}`}
              >
                <span>{stanceLabel}</span>
                {hasConfidence && (
                  <span className="font-mono tabular-nums opacity-90">
                    {(analysis.confidence_pct as number).toFixed(1)}%
                  </span>
                )}
              </span>
            )}
            <span className="font-mono text-[11px] tabular-nums text-muted">
              {analysis.trade_date}
            </span>
          </div>
        </div>

        <div className="mt-5 space-y-5">
          {sections.map((section, idx) => (
            <AnalysisParagraph
              key={section.heading}
              heading={section.heading}
              body={section.body}
              index={idx}
            />
          ))}
        </div>

        {keyRisks.length > 0 && (
          <div className="mt-5 space-y-2 border-t border-border/50 pt-4">
            <h3 className="text-xs font-medium uppercase tracking-wider text-muted">
              Key risks
            </h3>
            <ul className="flex flex-wrap gap-2">
              {keyRisks.map((risk, idx) => (
                <li
                  key={`${risk.slice(0, 24)}-${idx}`}
                  className="rounded-full border border-negative/25 bg-negative/[0.06] px-3 py-1 text-xs text-foreground/90"
                >
                  {risk}
                </li>
              ))}
            </ul>
          </div>
        )}

        {citations.length > 0 && (
          <details className="group mt-5 rounded-xl border border-border/60 bg-background/40 px-4 py-3">
            <summary className="flex cursor-pointer list-none items-center justify-between gap-2 text-xs font-medium text-foreground/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent">
              <span>Cited articles ({citations.length})</span>
              <ChevronDown
                className="h-4 w-4 text-muted transition-transform duration-200 group-open:rotate-180"
                aria-hidden="true"
              />
            </summary>
            <ul className="mt-3 space-y-2 border-t border-border/50 pt-3">
              {citations.map((item) => (
                <li
                  key={item.key}
                  className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 text-xs"
                >
                  {item.url ? (
                    <a
                      href={item.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-foreground/90 underline decoration-border underline-offset-2 transition-colors hover:text-accent hover:decoration-accent"
                    >
                      <span>{item.title}</span>
                      <ExternalLink
                        className="h-3 w-3 shrink-0 opacity-70"
                        aria-hidden="true"
                      />
                    </a>
                  ) : (
                    <span className="text-foreground/90">{item.title}</span>
                  )}
                  {item.source && (
                    <span className="text-[11px] text-muted">{item.source}</span>
                  )}
                </li>
              ))}
            </ul>
          </details>
        )}

        <div className="mt-5 space-y-1 border-t border-border/50 pt-3 text-[11px] text-muted">
          <p className="font-mono tabular-nums">
            {createdLabel ? `Generated ${createdLabel}` : `Trade date ${analysis.trade_date}`}
            {analysis.model ? ` · ${analysis.model}` : ""}
          </p>
          {analysis.disclaimer && <p>{analysis.disclaimer}</p>}
        </div>
      </GlassCard>
    );
  }

  const loginHref = `/login?next=${encodeURIComponent(`/stocks/${symbol}`)}`;
  const taskStatus = statusQuery.data?.status;
  const isPolling =
    Boolean(taskId) &&
    !timedOut &&
    taskStatus !== "done" &&
    taskStatus !== "failed" &&
    !statusQuery.isError;
  const failedMessage =
    taskStatus === "failed"
      ? statusQuery.data?.error ?? "Analysis generation failed."
      : timedOut
        ? "Generation is taking longer than 3 minutes. Please refresh later."
        : statusQuery.isError
          ? statusQuery.error.status === 403
            ? "Premium required to check analysis status."
            : statusQuery.error.message
          : null;

  return (
    <GlassCard className="p-6">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            AI Analysis
          </h2>
        </div>
        {!isPremium && (
          <span className="inline-flex items-center gap-1 rounded-full border border-accent/35 bg-accent/10 px-2.5 py-0.5 font-mono text-[11px] uppercase tracking-wider text-accent">
            <Crown className="h-3 w-3" aria-hidden="true" />
            Premium
          </span>
        )}
      </div>

      <div className="mt-4 space-y-4">
        {isPolling ? (
          <div
            role="status"
            aria-live="polite"
            className="flex flex-wrap items-center gap-3 rounded-xl border border-accent/25 bg-accent/[0.06] px-4 py-3 text-sm text-foreground/90"
          >
            <ThinkingDots />
            <span>
              {taskStatus === "running"
                ? `Synthesizing grounded research brief for ${symbol}…`
                : `Queued AI analysis for ${symbol}…`}
            </span>
          </div>
        ) : isPremium ? (
          <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
            <p className="max-w-xl text-sm text-muted">
              No cached AI analysis is available for {symbol} yet. Generate a
              grounded research brief citing macro context, recent news, and key
              risks (up to 5/hour).
            </p>
            <button
              type="button"
              onClick={handleGenerate}
              disabled={submitting}
              className="inline-flex shrink-0 items-center gap-2 rounded-full bg-accent px-5 py-2.5 text-sm font-medium text-accent-foreground shadow-sm transition-transform duration-150 hover:scale-[1.02] disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
            >
              <Sparkles className="h-4 w-4" aria-hidden="true" />
              {submitting ? "Starting…" : "Generate AI analysis"}
            </button>
          </div>
        ) : loggedIn ? (
          <p className="text-sm text-muted">
            No cached AI analysis is available for {symbol} yet. On-demand AI
            research brief generation is available on the Premium plan.
          </p>
        ) : (
          <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
            <p className="max-w-xl text-sm text-muted">
              No cached AI analysis is available for {symbol} yet. Log in with a
              Premium account to generate a grounded research brief on demand.
            </p>
            <Link
              href={loginHref}
              className="inline-flex shrink-0 items-center gap-2 rounded-full border border-border/80 bg-background/60 px-4 py-2 text-sm font-medium text-foreground transition-colors hover:border-accent/60 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              <Lock className="h-3.5 w-3.5" aria-hidden="true" />
              Log in
            </Link>
          </div>
        )}

        {(actionError || failedMessage) && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-xl border border-negative/30 bg-negative/10 px-3.5 py-2.5 text-xs text-negative"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{actionError ?? failedMessage}</span>
          </div>
        )}
      </div>
    </GlassCard>
  );
}
