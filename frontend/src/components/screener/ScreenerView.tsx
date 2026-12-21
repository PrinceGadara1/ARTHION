"use client";

import {
  flexRender,
  rowSortingFeature,
  tableFeatures,
  useTable,
  type ColumnDef,
  type SortingState,
} from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Check,
  Copy,
  Minus,
  RotateCcw,
  Search,
  TrendingDown,
  TrendingUp,
  X,
} from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
  useTransition,
} from "react";

import { AnimatedNumber, GlassCard } from "@/components/motion";
import { formatCrore, formatPct, formatPrice, formatRatio } from "@/lib/format";
import {
  applyFilters,
  CAP_BUCKET_VALUES,
  computePeBounds,
  countActiveFilters,
  DEFAULT_FILTERS,
  DEFAULT_SORT,
  extractSectors,
  parseFilters,
  RISK_VALUES,
  SENTIMENT_VALUES,
  serializeFilters,
  SIGNAL_VALUES,
  type CapBucket,
  type RiskFilter,
  type ScreenerFilters,
  type ScreenerUniverseItem,
  type SentimentFilter,
  type SignalFilter,
  type SortColumnId,
} from "@/lib/screener-filters";

const ROW_HEIGHT = 52;
const CARD_HEIGHT = 136;
const DEBOUNCE_MS = 250;
const STAGGER_ROW_LIMIT = 12;

const SCREENER_TABLE_FEATURES = tableFeatures({
  rowSortingFeature,
});
type ScreenerTableFeatures = typeof SCREENER_TABLE_FEATURES;

const CAP_LABELS: Record<CapBucket, string> = {
  mega: "Mega ≥₹5L cr",
  large: "Large ₹1–5L cr",
  mid: "Mid <₹1L cr",
};

const SENTIMENT_LABELS: Record<SentimentFilter, string> = {
  improving: "Improving",
  flat: "Flat",
  deteriorating: "Deteriorating",
};

const RISK_LABELS: Record<RiskFilter, string> = {
  LOW: "Low",
  MEDIUM: "Medium",
  HIGH: "High",
};

const COL_WIDTHS: Record<string, string> = {
  symbol: "130px",
  sector: "155px",
  close: "105px",
  day_change_pct: "90px",
  market_cap: "130px",
  pe: "80px",
  signal: "88px",
  confidence: "105px",
  risk: "95px",
  sentiment: "95px",
};

const NUMERIC_COLUMNS = new Set([
  "close",
  "day_change_pct",
  "market_cap",
  "pe",
  "confidence",
]);

function toggleInList<T extends string>(list: T[], value: T): T[] {
  const exists = list.includes(value);
  const next = exists ? list.filter((item) => item !== value) : [...list, value];
  return next.sort((a, b) => a.localeCompare(b));
}

function formatConfidence(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${Math.round(value * 100)}%`;
}

function SignalBadge({ signal }: { signal: string | null | undefined }) {
  const normalized = signal?.toUpperCase();
  if (!normalized) {
    return <span className="text-xs text-muted">—</span>;
  }
  const styles =
    normalized === "BUY"
      ? "bg-positive/15 text-positive border-positive/30"
      : normalized === "SELL"
        ? "bg-negative/15 text-negative border-negative/30"
        : "bg-accent/15 text-accent border-accent/30";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tracking-wide ${styles}`}
    >
      {normalized}
    </span>
  );
}

function RiskChip({ risk }: { risk: string | null | undefined }) {
  const normalized = risk?.toUpperCase();
  if (!normalized) {
    return <span className="text-xs text-muted">—</span>;
  }
  const label =
    normalized === "LOW"
      ? "Low"
      : normalized === "MEDIUM"
        ? "Medium"
        : normalized === "HIGH"
          ? "High"
          : risk;
  const styles =
    normalized === "LOW"
      ? "border-positive/30 text-positive bg-positive/10"
      : normalized === "MEDIUM"
        ? "border-accent/30 text-accent bg-accent/10"
        : normalized === "HIGH"
          ? "border-negative/30 text-negative bg-negative/10"
          : "border-border text-muted bg-background/40";
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium ${styles}`}
    >
      {label}
    </span>
  );
}

function SentimentTrend({
  trend,
  score,
}: {
  trend: ScreenerUniverseItem["sentiment_trend"];
  score: ScreenerUniverseItem["sentiment_score_7d"];
}) {
  const scoreHint =
    typeof score === "number" && Number.isFinite(score)
      ? ` (7d score ${score >= 0 ? "+" : ""}${score.toFixed(2)})`
      : "";

  if (trend === "improving") {
    return (
      <span
        className="inline-flex items-center gap-1 text-xs font-medium text-positive"
        title={`Improving${scoreHint}`}
        aria-label={`Improving sentiment${scoreHint}`}
      >
        <TrendingUp className="h-4 w-4" aria-hidden="true" />
        <span className="hidden lg:inline">Up</span>
      </span>
    );
  }
  if (trend === "deteriorating") {
    return (
      <span
        className="inline-flex items-center gap-1 text-xs font-medium text-negative"
        title={`Deteriorating${scoreHint}`}
        aria-label={`Deteriorating sentiment${scoreHint}`}
      >
        <TrendingDown className="h-4 w-4" aria-hidden="true" />
        <span className="hidden lg:inline">Down</span>
      </span>
    );
  }
  if (trend === "flat") {
    return (
      <span
        className="inline-flex items-center gap-1 text-xs font-medium text-muted"
        title={`Flat${scoreHint}`}
        aria-label={`Flat sentiment${scoreHint}`}
      >
        <Minus className="h-4 w-4" aria-hidden="true" />
        <span className="hidden lg:inline">Flat</span>
      </span>
    );
  }
  return (
    <span className="text-xs text-muted" title="No recent sentiment data" aria-label="No sentiment data">
      —
    </span>
  );
}

function ChipButton({
  active,
  onClick,
  children,
  tone = "neutral",
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
  tone?: "neutral" | "positive" | "accent" | "negative";
}) {
  const activeClass =
    tone === "positive"
      ? "border-positive/60 bg-positive/20 text-positive shadow-sm"
      : tone === "negative"
        ? "border-negative/60 bg-negative/20 text-negative shadow-sm"
        : tone === "accent"
          ? "border-accent/60 bg-accent/20 text-accent shadow-sm"
          : "border-accent/60 bg-accent/15 text-foreground shadow-sm";

  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={`inline-flex items-center rounded-full border px-2.5 py-1 text-xs font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 ${
        active
          ? activeClass
          : "border-border bg-background/50 text-muted hover:border-foreground/30 hover:text-foreground"
      }`}
    >
      {children}
    </button>
  );
}

export interface ScreenerViewProps {
  rows: ScreenerUniverseItem[];
  initialFilters: ScreenerFilters;
  asOf?: string | null;
  disclaimer?: string;
  devStressCount?: number | null;
}

export function ScreenerView({
  rows,
  initialFilters,
  asOf,
  disclaimer,
  devStressCount = null,
}: ScreenerViewProps) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const prefersReduced = useReducedMotion();
  const [, startTransition] = useTransition();

  const availableSectors = useMemo(() => extractSectors(rows), [rows]);
  const peBounds = useMemo(() => computePeBounds(rows), [rows]);

  // Keep a local draft of text & P/E inputs so typing/dragging never lags
  // while debouncing URL updates by 250 ms.
  const [filters, setFilters] = useState<ScreenerFilters>(initialFilters);
  const [qInput, setQInput] = useState<string>(initialFilters.q ?? "");
  const [peMinInput, setPeMinInput] = useState<string>(
    initialFilters.peMin !== undefined ? String(initialFilters.peMin) : ""
  );
  const [peMaxInput, setPeMaxInput] = useState<string>(
    initialFilters.peMax !== undefined ? String(initialFilters.peMax) : ""
  );
  const [copied, setCopied] = useState(false);

  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copiedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastPushedQueryRef = useRef<string>(serializeFilters(initialFilters).toString());

  // Sync from browser Back/Forward or external URL navigation.
  const currentSearchStr = searchParams.toString();
  useEffect(() => {
    const parsed = parseFilters(searchParams, availableSectors);
    const canonical = serializeFilters(parsed).toString();
    if (canonical === lastPushedQueryRef.current) {
      return;
    }
    lastPushedQueryRef.current = canonical;
    setFilters(parsed);
    setQInput(parsed.q ?? "");
    setPeMinInput(parsed.peMin !== undefined ? String(parsed.peMin) : "");
    setPeMaxInput(parsed.peMax !== undefined ? String(parsed.peMax) : "");
  }, [currentSearchStr, searchParams, availableSectors]);

  // Cleanup timers on unmount.
  useEffect(() => {
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
    };
  }, []);

  const replaceUrl = useCallback(
    (next: ScreenerFilters) => {
      const qs = serializeFilters(next);
      // Preserve dev-only stress query parameter so toggling filters keeps stress mode active.
      const stressParam = searchParams.get("stress");
      if (stressParam && process.env.NODE_ENV !== "production") {
        qs.set("stress", stressParam);
      }
      const nextFilterKey = serializeFilters(next).toString();
      lastPushedQueryRef.current = nextFilterKey;
      const queryString = qs.toString();
      const target = queryString ? `/screener?${queryString}` : "/screener";
      startTransition(() => {
        router.replace(target, { scroll: false });
      });
    },
    [router, searchParams, startTransition]
  );

  const commitFilters = useCallback(
    (next: ScreenerFilters) => {
      if (debounceRef.current) {
        clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      setFilters(next);
      replaceUrl(next);
    },
    [replaceUrl]
  );

  const scheduleUrlUpdate = useCallback(
    (next: ScreenerFilters) => {
      setFilters(next);
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(() => {
        debounceRef.current = null;
        replaceUrl(next);
      }, DEBOUNCE_MS);
    },
    [replaceUrl]
  );

  // Instant filter toggles
  const toggleSector = useCallback(
    (sector: string) => {
      commitFilters({ ...filters, sectors: toggleInList(filters.sectors, sector) });
    },
    [commitFilters, filters]
  );

  const toggleSignal = useCallback(
    (signal: SignalFilter) => {
      commitFilters({ ...filters, signals: toggleInList(filters.signals, signal) });
    },
    [commitFilters, filters]
  );

  const toggleRisk = useCallback(
    (risk: RiskFilter) => {
      commitFilters({ ...filters, risks: toggleInList(filters.risks, risk) });
    },
    [commitFilters, filters]
  );

  const toggleCap = useCallback(
    (cap: CapBucket) => {
      commitFilters({ ...filters, capBuckets: toggleInList(filters.capBuckets, cap) });
    },
    [commitFilters, filters]
  );

  const toggleSentiment = useCallback(
    (s: SentimentFilter) => {
      commitFilters({ ...filters, sentiment: toggleInList(filters.sentiment, s) });
    },
    [commitFilters, filters]
  );

  const handleQueryChange = useCallback(
    (value: string) => {
      setQInput(value);
      const trimmed = value.trim();
      scheduleUrlUpdate({ ...filters, q: trimmed.length > 0 ? trimmed : undefined });
    },
    [filters, scheduleUrlUpdate]
  );

  const parseBound = (raw: string): number | undefined => {
    const trimmed = raw.trim();
    if (!trimmed) return undefined;
    const n = Number(trimmed);
    return Number.isFinite(n) ? n : undefined;
  };

  const handlePeMinInput = useCallback(
    (raw: string) => {
      setPeMinInput(raw);
      scheduleUrlUpdate({ ...filters, peMin: parseBound(raw) });
    },
    [filters, scheduleUrlUpdate]
  );

  const handlePeMaxInput = useCallback(
    (raw: string) => {
      setPeMaxInput(raw);
      scheduleUrlUpdate({ ...filters, peMax: parseBound(raw) });
    },
    [filters, scheduleUrlUpdate]
  );

  const handlePeMinSlider = useCallback(
    (value: number) => {
      const currentMax = filters.peMax ?? peBounds.max;
      const clamped = Math.min(value, currentMax);
      const nextMin = clamped <= peBounds.min ? undefined : clamped;
      setPeMinInput(nextMin !== undefined ? String(nextMin) : "");
      scheduleUrlUpdate({ ...filters, peMin: nextMin });
    },
    [filters, peBounds.max, peBounds.min, scheduleUrlUpdate]
  );

  const handlePeMaxSlider = useCallback(
    (value: number) => {
      const currentMin = filters.peMin ?? peBounds.min;
      const clamped = Math.max(value, currentMin);
      const nextMax = clamped >= peBounds.max ? undefined : clamped;
      setPeMaxInput(nextMax !== undefined ? String(nextMax) : "");
      scheduleUrlUpdate({ ...filters, peMax: nextMax });
    },
    [filters, peBounds.max, peBounds.min, scheduleUrlUpdate]
  );

  const handleSort = useCallback(
    (columnId: SortColumnId) => {
      const isSame = filters.sort.id === columnId;
      const nextSort = isSame
        ? { id: columnId, desc: !filters.sort.desc }
        : {
            id: columnId,
            // Default numeric rank columns to descending on first click except P/E and Symbol/Sector.
            desc:
              columnId === "confidence" ||
              columnId === "market_cap" ||
              columnId === "day_change_pct" ||
              columnId === "signal" ||
              columnId === "sentiment",
          };
      commitFilters({ ...filters, sort: nextSort });
    },
    [commitFilters, filters]
  );

  const handleReset = useCallback(() => {
    setQInput("");
    setPeMinInput("");
    setPeMaxInput("");
    commitFilters({
      ...DEFAULT_FILTERS,
      sectors: [],
      signals: [],
      risks: [],
      capBuckets: [],
      sentiment: [],
      sort: { ...DEFAULT_SORT },
    });
  }, [commitFilters]);

  const handleCopyLink = useCallback(async () => {
    const qs = serializeFilters(filters).toString();
    const fullUrl =
      typeof window !== "undefined"
        ? `${window.location.origin}/screener${qs ? `?${qs}` : ""}`
        : "";
    try {
      await navigator.clipboard.writeText(fullUrl);
      setCopied(true);
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = setTimeout(() => setCopied(false), 2000);
    } catch {
      // Fallback for restricted clipboard contexts
      const input = document.createElement("input");
      input.value = fullUrl;
      document.body.appendChild(input);
      input.select();
      document.execCommand("copy");
      document.body.removeChild(input);
      setCopied(true);
      if (copiedTimerRef.current) clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = setTimeout(() => setCopied(false), 2000);
    }
  }, [filters]);

  const deferredFilters = useDeferredValue(filters);
  const filteredRows = useMemo(
    () => applyFilters(rows, deferredFilters),
    [rows, deferredFilters]
  );

  const activeFilterCount = countActiveFilters(filters);

  // Track filter changes to trigger a light stagger only for the first 12 rows after a change
  // (never on initial SSR paint so LCP is immediate).
  const filterSignature = useMemo(() => {
    const qs = serializeFilters({ ...deferredFilters, sort: { ...DEFAULT_SORT } });
    return qs.toString();
  }, [deferredFilters]);
  const prevFilterSigRef = useRef<string>(filterSignature);
  const [staggerEpoch, setStaggerEpoch] = useState(0);
  const [animateRows, setAnimateRows] = useState(false);

  useEffect(() => {
    if (prevFilterSigRef.current === filterSignature) return;
    prevFilterSigRef.current = filterSignature;
    if (prefersReduced) return;
    setStaggerEpoch((e) => e + 1);
    setAnimateRows(true);
    const timer = setTimeout(() => setAnimateRows(false), 550);
    return () => clearTimeout(timer);
  }, [filterSignature, prefersReduced]);

  const columns = useMemo<ColumnDef<ScreenerTableFeatures, ScreenerUniverseItem>[]>(
    () => [
      {
        id: "symbol",
        accessorKey: "symbol",
        header: "Symbol",
        cell: ({ row }) => (
          <Link
            href={`/stocks/${encodeURIComponent(row.original.symbol.replace(/#\d+$/, ""))}`}
            className="font-mono text-sm font-semibold tracking-tight text-foreground underline-offset-4 transition-colors hover:text-accent hover:underline"
          >
            {row.original.symbol}
          </Link>
        ),
      },
      {
        id: "sector",
        accessorKey: "sector",
        header: "Sector",
        cell: ({ row }) => (
          <span className="block truncate text-xs text-muted" title={row.original.sector ?? undefined}>
            {row.original.sector ?? "—"}
          </span>
        ),
      },
      {
        id: "close",
        accessorKey: "close",
        header: "Price",
        cell: ({ row }) => (
          <span className="font-mono text-sm tabular-nums text-foreground">
            {formatPrice(row.original.close)}
          </span>
        ),
      },
      {
        id: "day_change_pct",
        accessorKey: "day_change_pct",
        header: "Day %",
        cell: ({ row }) => {
          const val = row.original.day_change_pct;
          const color =
            val === null || val === undefined || !Number.isFinite(val)
              ? "text-muted"
              : val > 0
                ? "text-positive"
                : val < 0
                  ? "text-negative"
                  : "text-muted";
          return (
            <span className={`font-mono text-sm font-medium tabular-nums ${color}`}>
              {formatPct(val)}
            </span>
          );
        },
      },
      {
        id: "market_cap",
        accessorKey: "market_cap",
        header: "Market Cap",
        cell: ({ row }) => (
          <span className="font-mono text-xs tabular-nums text-foreground/90">
            {formatCrore(row.original.market_cap)}
          </span>
        ),
      },
      {
        id: "pe",
        accessorKey: "pe_ratio",
        header: "P/E",
        cell: ({ row }) => (
          <span className="font-mono text-sm tabular-nums text-foreground/90">
            {formatRatio(row.original.pe_ratio)}
          </span>
        ),
      },
      {
        id: "signal",
        accessorKey: "signal",
        header: "Signal",
        cell: ({ row }) => <SignalBadge signal={row.original.signal} />,
      },
      {
        id: "confidence",
        accessorKey: "confidence",
        header: "Confidence",
        cell: ({ row }) => {
          const val = row.original.confidence;
          const pct =
            typeof val === "number" && Number.isFinite(val)
              ? Math.max(0, Math.min(100, Math.round(val * 100)))
              : null;
          if (pct === null) {
            return <span className="text-xs text-muted">—</span>;
          }
          return (
            <div className="flex items-center justify-end gap-2">
              <span
                className="hidden h-1.5 w-10 overflow-hidden rounded-full bg-border/70 lg:block"
                aria-hidden="true"
              >
                <span
                  className="block h-full rounded-full bg-accent/80"
                  style={{ width: `${pct}%` }}
                />
              </span>
              <span className="font-mono text-xs tabular-nums text-foreground/90">
                {formatConfidence(val)}
              </span>
            </div>
          );
        },
      },
      {
        id: "risk",
        accessorKey: "risk_rating",
        header: "Risk",
        cell: ({ row }) => <RiskChip risk={row.original.risk_rating} />,
      },
      {
        id: "sentiment",
        accessorKey: "sentiment_trend",
        header: "Sentiment",
        cell: ({ row }) => (
          <SentimentTrend
            trend={row.original.sentiment_trend}
            score={row.original.sentiment_score_7d}
          />
        ),
      },
    ],
    []
  );

  const sortingState: SortingState = useMemo(
    () => [{ id: filters.sort.id, desc: filters.sort.desc }],
    [filters.sort.id, filters.sort.desc]
  );

  // TanStack Table v9 manages column metadata, sorting state & cell renderers;
  // filtering & sorting (nulls always last) are already computed by applyFilters().
  const table = useTable({
    features: SCREENER_TABLE_FEATURES,
    data: filteredRows,
    columns,
    state: { sorting: sortingState },
    manualSorting: true,
    getRowId: (row) => row.symbol,
  });

  const tableRows = table.getCoreRowModel().rows;

  const desktopScrollRef = useRef<HTMLDivElement>(null);
  const mobileScrollRef = useRef<HTMLDivElement>(null);

  const rowVirtualizer = useVirtualizer({
    count: tableRows.length,
    getScrollElement: () => desktopScrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 8,
    initialRect: { width: 1080, height: 600 },
  });

  const mobileVirtualizer = useVirtualizer({
    count: tableRows.length,
    getScrollElement: () => mobileScrollRef.current,
    estimateSize: () => CARD_HEIGHT,
    overscan: 6,
    initialRect: { width: 390, height: 560 },
  });

  const virtualRows = rowVirtualizer.getVirtualItems();
  const totalSize = rowVirtualizer.getTotalSize();
  const paddingTop = virtualRows.length > 0 ? virtualRows[0].start : 0;
  const paddingBottom =
    virtualRows.length > 0
      ? totalSize - virtualRows[virtualRows.length - 1].end
      : 0;

  // Compute P/E slider visual range percentages
  const peRangeSpan = Math.max(1, peBounds.max - peBounds.min);
  const sliderMinVal = Math.max(
    peBounds.min,
    Math.min(peBounds.max, filters.peMin ?? peBounds.min)
  );
  const sliderMaxVal = Math.max(
    peBounds.min,
    Math.min(peBounds.max, filters.peMax ?? peBounds.max)
  );
  const rangeLeftPct = ((Math.min(sliderMinVal, sliderMaxVal) - peBounds.min) / peRangeSpan) * 100;
  const rangeWidthPct =
    ((Math.max(sliderMinVal, sliderMaxVal) - Math.min(sliderMinVal, sliderMaxVal)) /
      peRangeSpan) *
    100;

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="font-display text-3xl tracking-tight text-foreground sm:text-4xl">
              Screener
            </h1>
            {devStressCount !== null && (
              <span className="rounded-full border border-accent/40 bg-accent/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-accent">
                DEV stress: {devStressCount} rows
              </span>
            )}
          </div>
          <p className="text-sm text-muted">
            Filter and sort NIFTY 50 stocks. Every filter lives in the URL — share the link to reproduce this exact view.
            {asOf ? (
              <span className="ml-2 font-mono text-xs text-muted/80">
                As of {asOf}
              </span>
            ) : null}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="flex items-center gap-1.5 rounded-full border border-border bg-card/70 px-3 py-1.5 text-xs text-muted backdrop-blur-md"
            aria-live="polite"
          >
            <AnimatedNumber
              value={filteredRows.length}
              format={{ maximumFractionDigits: 0 }}
              className="font-semibold text-foreground"
            />
            <span>of</span>
            <span className="font-mono tabular-nums text-foreground/80">
              {rows.length}
            </span>
            <span>{filteredRows.length === 1 ? "stock" : "stocks"}</span>
          </div>

          <button
            type="button"
            onClick={handleCopyLink}
            className="inline-flex items-center gap-1.5 rounded-full border border-border bg-card/70 px-3 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-accent/50 hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-positive" aria-hidden="true" />
                <span className="text-positive">Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Copy link</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={handleReset}
            disabled={
              activeFilterCount === 0 &&
              filters.sort.id === DEFAULT_SORT.id &&
              filters.sort.desc === DEFAULT_SORT.desc
            }
            className="inline-flex items-center gap-1.5 rounded-full border border-border bg-card/70 px-3 py-1.5 text-xs font-medium text-foreground backdrop-blur-md transition-colors hover:border-negative/50 hover:text-negative disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Filter Bar */}
      <GlassCard className="space-y-4 p-4 sm:p-5">
        {/* Top row: Search + P/E Dual Range */}
        <div className="grid gap-4 md:grid-cols-[minmax(220px,1fr)_minmax(280px,1.2fr)]">
          <div className="space-y-1.5">
            <label
              htmlFor="screener-search"
              className="text-[11px] font-semibold uppercase tracking-wider text-muted"
            >
              Symbol Search
            </label>
            <div className="relative">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted"
                aria-hidden="true"
              />
              <input
                id="screener-search"
                type="search"
                value={qInput}
                onChange={(e) => handleQueryChange(e.target.value)}
                placeholder="Search symbol (e.g. RELIANCE, TCS)..."
                autoComplete="off"
                className="w-full rounded-xl border border-border bg-background/60 py-2 pl-9 pr-8 text-sm text-foreground placeholder:text-muted/70 focus:border-accent/60 focus:outline-none focus:ring-2 focus:ring-accent/30"
              />
              {qInput && (
                <button
                  type="button"
                  onClick={() => handleQueryChange("")}
                  aria-label="Clear symbol search"
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-0.5 text-muted hover:text-foreground"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                P/E Ratio Range
              </span>
              <span className="font-mono text-[11px] tabular-nums text-muted">
                {filters.peMin ?? peBounds.min} – {filters.peMax ?? peBounds.max}
              </span>
            </div>

            <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <input
                type="number"
                inputMode="decimal"
                aria-label="Minimum P/E"
                placeholder={String(peBounds.min)}
                value={peMinInput}
                onChange={(e) => handlePeMinInput(e.target.value)}
                className="w-full rounded-lg border border-border bg-background/60 px-2.5 py-1.5 font-mono text-xs tabular-nums text-foreground placeholder:text-muted/60 focus:border-accent/60 focus:outline-none focus:ring-2 focus:ring-accent/30 sm:w-20"
              />

              <div className="relative flex h-8 w-full shrink-0 items-center sm:w-auto sm:flex-1">
                <div className="h-1.5 w-full rounded-full bg-border/80" />
                <div
                  className="absolute h-1.5 rounded-full bg-accent"
                  style={{ left: `${rangeLeftPct}%`, width: `${rangeWidthPct}%` }}
                />
                <input
                  type="range"
                  aria-label="Minimum P/E slider"
                  min={peBounds.min}
                  max={peBounds.max}
                  step={1}
                  value={sliderMinVal}
                  onChange={(e) => handlePeMinSlider(Number(e.target.value))}
                  className="screener-range-input pointer-events-none absolute inset-0 h-8 w-full appearance-none bg-transparent"
                />
                <input
                  type="range"
                  aria-label="Maximum P/E slider"
                  min={peBounds.min}
                  max={peBounds.max}
                  step={1}
                  value={sliderMaxVal}
                  onChange={(e) => handlePeMaxSlider(Number(e.target.value))}
                  className="screener-range-input pointer-events-none absolute inset-0 h-8 w-full appearance-none bg-transparent"
                />
              </div>

              <input
                type="number"
                inputMode="decimal"
                aria-label="Maximum P/E"
                placeholder={String(peBounds.max)}
                value={peMaxInput}
                onChange={(e) => handlePeMaxInput(e.target.value)}
                className="w-full rounded-lg border border-border bg-background/60 px-2.5 py-1.5 font-mono text-xs tabular-nums text-foreground placeholder:text-muted/60 focus:border-accent/60 focus:outline-none focus:ring-2 focus:ring-accent/30 sm:w-20"
              />
            </div>
          </div>
        </div>

        {/* Chip groups */}
        <div className="grid gap-3 pt-1 lg:grid-cols-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-muted">
              Signal
            </span>
            {SIGNAL_VALUES.map((sig) => (
              <ChipButton
                key={sig}
                active={filters.signals.includes(sig)}
                onClick={() => toggleSignal(sig)}
                tone={
                  sig === "BUY"
                    ? "positive"
                    : sig === "SELL"
                      ? "negative"
                      : "accent"
                }
              >
                {sig}
              </ChipButton>
            ))}

            <span className="ml-2 mr-1 text-[11px] font-semibold uppercase tracking-wider text-muted">
              Risk
            </span>
            {RISK_VALUES.map((risk) => (
              <ChipButton
                key={risk}
                active={filters.risks.includes(risk)}
                onClick={() => toggleRisk(risk)}
                tone={
                  risk === "LOW"
                    ? "positive"
                    : risk === "HIGH"
                      ? "negative"
                      : "accent"
                }
              >
                {RISK_LABELS[risk]}
              </ChipButton>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-muted">
              Cap
            </span>
            {CAP_BUCKET_VALUES.map((cap) => (
              <ChipButton
                key={cap}
                active={filters.capBuckets.includes(cap)}
                onClick={() => toggleCap(cap)}
              >
                {CAP_LABELS[cap]}
              </ChipButton>
            ))}

            <span className="ml-2 mr-1 text-[11px] font-semibold uppercase tracking-wider text-muted">
              Sentiment
            </span>
            {SENTIMENT_VALUES.map((s) => (
              <ChipButton
                key={s}
                active={filters.sentiment.includes(s)}
                onClick={() => toggleSentiment(s)}
                tone={
                  s === "improving"
                    ? "positive"
                    : s === "deteriorating"
                      ? "negative"
                      : "neutral"
                }
              >
                {SENTIMENT_LABELS[s]}
              </ChipButton>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-3">
          <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-muted">
            Sector
          </span>
          {availableSectors.map((sector) => (
            <ChipButton
              key={sector}
              active={filters.sectors.includes(sector)}
              onClick={() => toggleSector(sector)}
            >
              {sector}
            </ChipButton>
          ))}
        </div>
      </GlassCard>

      {/* Results Area */}
      {filteredRows.length === 0 ? (
        <GlassCard className="flex flex-col items-center justify-center gap-3 px-6 py-14 text-center">
          <h2 className="font-display text-2xl text-foreground">
            No stocks match
          </h2>
          <p className="max-w-md text-sm text-muted">
            Try relaxing your P/E range, removing a sector or risk chip, or clearing the symbol search to see more NIFTY 50 stocks.
          </p>
          <button
            type="button"
            onClick={handleReset}
            className="mt-1 inline-flex items-center gap-1.5 rounded-full border border-accent/50 bg-accent/15 px-4 py-2 text-xs font-semibold text-accent transition-colors hover:bg-accent/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset filters
          </button>
        </GlassCard>
      ) : (
        <>
          {/* Desktop virtualised table */}
          <GlassCard className="hidden overflow-hidden md:block">
            <div
              ref={desktopScrollRef}
              className="max-h-[600px] overflow-auto"
              role="region"
              aria-label="Screener results table"
              tabIndex={0}
            >
              <table
                role="table"
                className="w-full min-w-[980px] table-fixed border-collapse text-left"
              >
                <colgroup>
                  {columns.map((col) => (
                    <col
                      key={col.id}
                      style={{ width: COL_WIDTHS[col.id ?? ""] ?? "100px" }}
                    />
                  ))}
                </colgroup>

                <thead className="sticky top-0 z-10 border-b border-border bg-card/95 backdrop-blur-md">
                  {table.getHeaderGroups().map((headerGroup) => (
                    <tr key={headerGroup.id} role="row">
                      {headerGroup.headers.map((header) => {
                        const colId = header.column.id as SortColumnId;
                        const isSorted = filters.sort.id === colId;
                        const ariaSort = isSorted
                          ? filters.sort.desc
                            ? "descending"
                            : "ascending"
                          : "none";
                        const isNumeric = NUMERIC_COLUMNS.has(colId);

                        return (
                          <th
                            key={header.id}
                            scope="col"
                            role="columnheader"
                            aria-sort={ariaSort}
                            className={`px-3 py-3 text-[11px] font-semibold uppercase tracking-wider text-muted ${
                              isNumeric ? "text-right" : "text-left"
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => handleSort(colId)}
                              className={`inline-flex items-center gap-1 rounded-sm transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 ${
                                isSorted ? "text-accent" : ""
                              } ${isNumeric ? "flex-row-reverse" : ""}`}
                            >
                              <span>
                                {flexRender(
                                  header.column.columnDef.header,
                                  header.getContext()
                                )}
                              </span>
                              {isSorted ? (
                                filters.sort.desc ? (
                                  <ArrowDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                ) : (
                                  <ArrowUp className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                )
                              ) : (
                                <ArrowUpDown
                                  className="h-3 w-3 shrink-0 opacity-45"
                                  aria-hidden="true"
                                />
                              )}
                            </button>
                          </th>
                        );
                      })}
                    </tr>
                  ))}
                </thead>

                <tbody role="rowgroup" className="divide-y divide-border/50">
                  {paddingTop > 0 && (
                    <tr aria-hidden="true">
                      <td
                        colSpan={columns.length}
                        style={{ height: `${paddingTop}px`, padding: 0, border: 0 }}
                      />
                    </tr>
                  )}

                  {virtualRows.map((virtualRow) => {
                    const row = tableRows[virtualRow.index];
                    if (!row) return null;
                    const shouldStagger =
                      animateRows &&
                      !prefersReduced &&
                      virtualRow.index < STAGGER_ROW_LIMIT;

                    const cells = row.getAllCells().map((cell) => {
                      const isNumeric = NUMERIC_COLUMNS.has(cell.column.id);
                      return (
                        <td
                          key={cell.id}
                          role="cell"
                          className={`overflow-hidden px-3 py-2 align-middle ${
                            isNumeric ? "text-right" : "text-left"
                          }`}
                        >
                          {flexRender(
                            cell.column.columnDef.cell,
                            cell.getContext()
                          )}
                        </td>
                      );
                    });

                    if (shouldStagger) {
                      return (
                        <m.tr
                          key={`${staggerEpoch}-${row.id}`}
                          role="row"
                          initial={{ opacity: 0, y: 6 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{
                            duration: 0.22,
                            delay: virtualRow.index * 0.025,
                            ease: [0.22, 1, 0.36, 1],
                          }}
                          style={{ height: `${ROW_HEIGHT}px` }}
                          className="transition-colors hover:bg-foreground/[0.03]"
                        >
                          {cells}
                        </m.tr>
                      );
                    }

                    return (
                      <tr
                        key={row.id}
                        role="row"
                        style={{ height: `${ROW_HEIGHT}px` }}
                        className="transition-colors hover:bg-foreground/[0.03]"
                      >
                        {cells}
                      </tr>
                    );
                  })}

                  {paddingBottom > 0 && (
                    <tr aria-hidden="true">
                      <td
                        colSpan={columns.length}
                        style={{ height: `${paddingBottom}px`, padding: 0, border: 0 }}
                      />
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </GlassCard>

          {/* Mobile virtualised stacked card list */}
          <div className="space-y-2 md:hidden">
            <div className="flex items-center justify-between gap-2 px-1">
              <label
                htmlFor="mobile-sort"
                className="text-[11px] font-semibold uppercase tracking-wider text-muted"
              >
                Sort by
              </label>
              <div className="flex items-center gap-1.5">
                <select
                  id="mobile-sort"
                  value={filters.sort.id}
                  onChange={(e) =>
                    commitFilters({
                      ...filters,
                      sort: {
                        id: e.target.value as SortColumnId,
                        desc: filters.sort.desc,
                      },
                    })
                  }
                  className="rounded-lg border border-border bg-card px-2.5 py-1 text-xs text-foreground focus:border-accent/60 focus:outline-none"
                >
                  <option value="symbol">Symbol</option>
                  <option value="sector">Sector</option>
                  <option value="close">Price</option>
                  <option value="day_change_pct">Day %</option>
                  <option value="market_cap">Market Cap</option>
                  <option value="pe">P/E</option>
                  <option value="signal">Signal</option>
                  <option value="confidence">Confidence</option>
                  <option value="risk">Risk</option>
                  <option value="sentiment">Sentiment</option>
                </select>
                <button
                  type="button"
                  onClick={() =>
                    commitFilters({
                      ...filters,
                      sort: { ...filters.sort, desc: !filters.sort.desc },
                    })
                  }
                  aria-label={filters.sort.desc ? "Sort ascending" : "Sort descending"}
                  className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-border bg-card text-foreground"
                >
                  {filters.sort.desc ? (
                    <ArrowDown className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ArrowUp className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>

            <div
              ref={mobileScrollRef}
              className="max-h-[65vh] overflow-auto pr-0.5"
              aria-label="Screener results cards"
            >
              <div
                style={{
                  height: `${mobileVirtualizer.getTotalSize()}px`,
                  position: "relative",
                  width: "100%",
                }}
              >
                {mobileVirtualizer.getVirtualItems().map((vItem) => {
                  const row = tableRows[vItem.index];
                  if (!row) return null;
                  const item = row.original;
                  const dayVal = item.day_change_pct;
                  const dayColor =
                    dayVal === null || dayVal === undefined || !Number.isFinite(dayVal)
                      ? "text-muted"
                      : dayVal > 0
                        ? "text-positive"
                        : dayVal < 0
                          ? "text-negative"
                          : "text-muted";

                  return (
                    <div
                      key={row.id}
                      style={{
                        position: "absolute",
                        top: 0,
                        left: 0,
                        width: "100%",
                        height: `${CARD_HEIGHT - 8}px`,
                        transform: `translateY(${vItem.start}px)`,
                      }}
                    >
                      <GlassCard className="flex h-full flex-col justify-between p-3.5">
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <Link
                              href={`/stocks/${encodeURIComponent(item.symbol.replace(/#\d+$/, ""))}`}
                              className="font-mono text-sm font-semibold text-foreground hover:text-accent"
                            >
                              {item.symbol}
                            </Link>
                            <p className="truncate text-[11px] text-muted">
                              {item.sector ?? "—"}
                            </p>
                          </div>
                          <div className="text-right">
                            <div className="font-mono text-sm font-medium tabular-nums text-foreground">
                              {formatPrice(item.close)}
                            </div>
                            <div className={`font-mono text-xs tabular-nums ${dayColor}`}>
                              {formatPct(dayVal)}
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center justify-between gap-2 text-[11px] text-muted">
                          <span className="font-mono tabular-nums">
                            {formatCrore(item.market_cap)}
                          </span>
                          <span className="font-mono tabular-nums">
                            P/E {formatRatio(item.pe_ratio)}
                          </span>
                          <span className="font-mono tabular-nums">
                            Conf {formatConfidence(item.confidence)}
                          </span>
                        </div>

                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5">
                            <SignalBadge signal={item.signal} />
                            <RiskChip risk={item.risk_rating} />
                          </div>
                          <SentimentTrend
                            trend={item.sentiment_trend}
                            score={item.sentiment_score_7d}
                          />
                        </div>
                      </GlassCard>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </>
      )}

      {disclaimer ? (
        <p className="px-1 text-center text-[11px] text-muted/80">{disclaimer}</p>
      ) : null}
    </div>
  );
}
