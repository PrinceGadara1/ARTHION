import { z } from "zod";

import type { components } from "@/types/api";

export type ScreenerUniverseItem = components["schemas"]["ScreenerUniverseItem"];

export const SIGNAL_VALUES = ["BUY", "HOLD", "SELL"] as const;
export type SignalFilter = (typeof SIGNAL_VALUES)[number];

export const RISK_VALUES = ["LOW", "MEDIUM", "HIGH"] as const;
export type RiskFilter = (typeof RISK_VALUES)[number];

export const CAP_BUCKET_VALUES = ["mega", "large", "mid"] as const;
export type CapBucket = (typeof CAP_BUCKET_VALUES)[number];

export const SENTIMENT_VALUES = ["improving", "flat", "deteriorating"] as const;
export type SentimentFilter = (typeof SENTIMENT_VALUES)[number];

export const SORT_COLUMN_IDS = [
  "symbol",
  "sector",
  "close",
  "day_change_pct",
  "market_cap",
  "pe",
  "signal",
  "confidence",
  "risk",
  "sentiment",
] as const;
export type SortColumnId = (typeof SORT_COLUMN_IDS)[number];

export const DEFAULT_SORT: { id: SortColumnId; desc: boolean } = {
  id: "symbol",
  desc: false,
};

export const LAKH_CRORE_IN_RUPEES = 1e12;
export const MEGA_CAP_MIN = 5 * LAKH_CRORE_IN_RUPEES;
export const LARGE_CAP_MIN = 1 * LAKH_CRORE_IN_RUPEES;

export const screenerFiltersSchema = z.object({
  sectors: z.array(z.string().min(1).max(64)),
  signals: z.array(z.enum(SIGNAL_VALUES)),
  risks: z.array(z.enum(RISK_VALUES)),
  capBuckets: z.array(z.enum(CAP_BUCKET_VALUES)),
  peMin: z.number().finite().optional(),
  peMax: z.number().finite().optional(),
  sentiment: z.array(z.enum(SENTIMENT_VALUES)),
  q: z.string().min(1).max(64).optional(),
  sort: z.object({
    id: z.enum(SORT_COLUMN_IDS),
    desc: z.boolean(),
  }),
});

export type ScreenerFilters = z.infer<typeof screenerFiltersSchema>;

export const DEFAULT_FILTERS: ScreenerFilters = {
  sectors: [],
  signals: [],
  risks: [],
  capBuckets: [],
  peMin: undefined,
  peMax: undefined,
  sentiment: [],
  q: undefined,
  sort: { ...DEFAULT_SORT },
};

export type RawSearchParams =
  | URLSearchParams
  | { getAll(name: string): string[]; get(name: string): string | null }
  | Record<string, string | string[] | undefined>;

const SIGNAL_SET = new Set<string>(SIGNAL_VALUES);
const RISK_SET = new Set<string>(RISK_VALUES);
const CAP_SET = new Set<string>(CAP_BUCKET_VALUES);
const SENTIMENT_SET = new Set<string>(SENTIMENT_VALUES);
const SORT_ID_SET = new Set<string>(SORT_COLUMN_IDS);

const SIGNAL_RANK: Record<SignalFilter, number> = {
  SELL: 0,
  HOLD: 1,
  BUY: 2,
};

const RISK_RANK: Record<RiskFilter, number> = {
  LOW: 0,
  MEDIUM: 1,
  HIGH: 2,
};

const SENTIMENT_RANK: Record<SentimentFilter, number> = {
  deteriorating: -1,
  flat: 0,
  improving: 1,
};

function readAll(params: RawSearchParams, key: string): string[] {
  if (typeof (params as URLSearchParams).getAll === "function") {
    return (params as URLSearchParams).getAll(key);
  }
  const value = (params as Record<string, string | string[] | undefined>)[key];
  if (value === undefined) return [];
  return Array.isArray(value) ? value : [value];
}

function readFirst(params: RawSearchParams, key: string): string | undefined {
  const values = readAll(params, key);
  return values.length > 0 ? values[0] : undefined;
}

function splitTokens(rawValues: string[]): string[] {
  const out: string[] = [];
  for (const raw of rawValues) {
    if (typeof raw !== "string") continue;
    for (const part of raw.split(",")) {
      const trimmed = part.trim();
      if (trimmed.length > 0) out.push(trimmed);
    }
  }
  return out;
}

function dedupe<T>(items: T[]): T[] {
  return Array.from(new Set(items));
}

function parseFiniteNumber(raw: string | undefined): number | undefined {
  if (raw === undefined) return undefined;
  const trimmed = raw.trim();
  if (trimmed === "") return undefined;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function parseSort(
  raw: string | undefined
): { id: SortColumnId; desc: boolean } {
  if (raw === undefined) return { ...DEFAULT_SORT };
  let trimmed = raw.trim();
  if (!trimmed) return { ...DEFAULT_SORT };

  let desc = false;
  if (trimmed.startsWith("-")) {
    desc = true;
    trimmed = trimmed.slice(1).trim();
  } else if (trimmed.includes(":")) {
    const [colPart, dirPart] = trimmed.split(":", 2);
    trimmed = (colPart ?? "").trim();
    const dir = (dirPart ?? "").trim().toLowerCase();
    if (dir === "desc") {
      desc = true;
    } else if (dir !== "asc" && dir !== "") {
      return { ...DEFAULT_SORT };
    }
  }

  const normalized = trimmed.toLowerCase();
  if (!SORT_ID_SET.has(normalized)) {
    return { ...DEFAULT_SORT };
  }
  return { id: normalized as SortColumnId, desc };
}

function isSafeSectorToken(token: string): boolean {
  return token.length >= 1 && token.length <= 64 && /^[\w\s&./-]+$/.test(token);
}

/**
 * Parse URL search params into a validated ScreenerFilters object.
 * Garbage-tolerant: unknown or malformed values are dropped and never throw.
 * Pass `knownSectors` to additionally drop unrecognized sector names and
 * normalize their casing.
 */
export function parseFilters(
  searchParams: RawSearchParams,
  knownSectors?: readonly string[]
): ScreenerFilters {
  try {
    const sectorLookup = knownSectors
      ? new Map(knownSectors.map((s) => [s.toLowerCase(), s]))
      : null;

    const sectors = dedupe(
      splitTokens(readAll(searchParams, "sector")).flatMap((token) => {
        if (!isSafeSectorToken(token)) return [];
        if (sectorLookup) {
          const matched = sectorLookup.get(token.toLowerCase());
          return matched ? [matched] : [];
        }
        return [token];
      })
    );

    const signals = dedupe(
      splitTokens(readAll(searchParams, "signal"))
        .map((t) => t.toUpperCase())
        .filter((t): t is SignalFilter => SIGNAL_SET.has(t))
    );

    const risks = dedupe(
      splitTokens(readAll(searchParams, "risk"))
        .map((t) => t.toUpperCase())
        .filter((t): t is RiskFilter => RISK_SET.has(t))
    );

    const capBuckets = dedupe(
      splitTokens(readAll(searchParams, "cap"))
        .map((t) => t.toLowerCase())
        .filter((t): t is CapBucket => CAP_SET.has(t))
    );

    const sentiment = dedupe(
      splitTokens(readAll(searchParams, "sentiment"))
        .map((t) => t.toLowerCase())
        .filter((t): t is SentimentFilter => SENTIMENT_SET.has(t))
    );

    const peMin = parseFiniteNumber(readFirst(searchParams, "peMin"));
    const peMax = parseFiniteNumber(readFirst(searchParams, "peMax"));

    const rawQ = readFirst(searchParams, "q")?.trim();
    const q = rawQ && rawQ.length > 0 ? rawQ.slice(0, 64) : undefined;

    const sort = parseSort(readFirst(searchParams, "sort"));

    return {
      sectors,
      signals,
      risks,
      capBuckets,
      peMin,
      peMax,
      sentiment,
      q,
      sort,
    };
  } catch {
    return {
      ...DEFAULT_FILTERS,
      sectors: [],
      signals: [],
      risks: [],
      capBuckets: [],
      sentiment: [],
      sort: { ...DEFAULT_SORT },
    };
  }
}

/**
 * Serialize ScreenerFilters into URLSearchParams, omitting defaults
 * so URLs stay short and shareable.
 */
export function serializeFilters(filters: ScreenerFilters): URLSearchParams {
  const params = new URLSearchParams();

  if (filters.sectors.length > 0) {
    params.set("sector", dedupe(filters.sectors).join(","));
  }
  if (filters.signals.length > 0) {
    params.set("signal", dedupe(filters.signals).join(","));
  }
  if (filters.risks.length > 0) {
    params.set("risk", dedupe(filters.risks).join(","));
  }
  if (filters.capBuckets.length > 0) {
    params.set("cap", dedupe(filters.capBuckets).join(","));
  }
  if (filters.peMin !== undefined && Number.isFinite(filters.peMin)) {
    params.set("peMin", String(filters.peMin));
  }
  if (filters.peMax !== undefined && Number.isFinite(filters.peMax)) {
    params.set("peMax", String(filters.peMax));
  }
  if (filters.sentiment.length > 0) {
    params.set("sentiment", dedupe(filters.sentiment).join(","));
  }
  const trimmedQ = filters.q?.trim();
  if (trimmedQ) {
    params.set("q", trimmedQ);
  }
  if (
    filters.sort.id !== DEFAULT_SORT.id ||
    filters.sort.desc !== DEFAULT_SORT.desc
  ) {
    params.set(
      "sort",
      filters.sort.desc ? `-${filters.sort.id}` : filters.sort.id
    );
  }

  return params;
}

export function getCapBucket(
  marketCap: number | null | undefined
): CapBucket | null {
  if (
    marketCap === null ||
    marketCap === undefined ||
    !Number.isFinite(marketCap)
  ) {
    return null;
  }
  if (marketCap >= MEGA_CAP_MIN) return "mega";
  if (marketCap >= LARGE_CAP_MIN) return "large";
  return "mid";
}

function getSortValue(
  row: ScreenerUniverseItem,
  id: SortColumnId
): string | number | null {
  switch (id) {
    case "symbol":
      return row.symbol;
    case "sector":
      return row.sector ?? null;
    case "close":
      return typeof row.close === "number" && Number.isFinite(row.close)
        ? row.close
        : null;
    case "day_change_pct":
      return typeof row.day_change_pct === "number" &&
        Number.isFinite(row.day_change_pct)
        ? row.day_change_pct
        : null;
    case "market_cap":
      return typeof row.market_cap === "number" &&
        Number.isFinite(row.market_cap)
        ? row.market_cap
        : null;
    case "pe":
      return typeof row.pe_ratio === "number" && Number.isFinite(row.pe_ratio)
        ? row.pe_ratio
        : null;
    case "signal": {
      const normalized = row.signal?.toUpperCase();
      return normalized && normalized in SIGNAL_RANK
        ? SIGNAL_RANK[normalized as SignalFilter]
        : null;
    }
    case "confidence":
      return typeof row.confidence === "number" &&
        Number.isFinite(row.confidence)
        ? row.confidence
        : null;
    case "risk": {
      const normalized = row.risk_rating?.toUpperCase();
      return normalized && normalized in RISK_RANK
        ? RISK_RANK[normalized as RiskFilter]
        : null;
    }
    case "sentiment": {
      if (
        typeof row.sentiment_score_7d === "number" &&
        Number.isFinite(row.sentiment_score_7d)
      ) {
        return row.sentiment_score_7d;
      }
      if (row.sentiment_trend && row.sentiment_trend in SENTIMENT_RANK) {
        return SENTIMENT_RANK[row.sentiment_trend];
      }
      return null;
    }
  }
}

/**
 * Filter and sort universe rows according to `filters`.
 * Does not mutate `rows`. Sorting always places null/missing values last.
 */
export function applyFilters(
  rows: readonly ScreenerUniverseItem[],
  filters: ScreenerFilters
): ScreenerUniverseItem[] {
  const sectorSet = new Set(filters.sectors.map((s) => s.toLowerCase()));
  const signalSet = new Set(filters.signals);
  const riskSet = new Set(filters.risks);
  const capSet = new Set(filters.capBuckets);
  const sentimentSet = new Set(filters.sentiment);
  const hasPeBound =
    filters.peMin !== undefined || filters.peMax !== undefined;
  const query = filters.q?.trim().toLowerCase() ?? "";

  const filtered = rows.filter((row) => {
    if (sectorSet.size > 0) {
      if (!row.sector || !sectorSet.has(row.sector.toLowerCase())) {
        return false;
      }
    }
    if (signalSet.size > 0) {
      const sig = row.signal?.toUpperCase() as SignalFilter | undefined;
      if (!sig || !signalSet.has(sig)) {
        return false;
      }
    }
    if (riskSet.size > 0) {
      const risk = row.risk_rating?.toUpperCase() as RiskFilter | undefined;
      if (!risk || !riskSet.has(risk)) {
        return false;
      }
    }
    if (capSet.size > 0) {
      const bucket = getCapBucket(row.market_cap);
      if (bucket === null || !capSet.has(bucket)) {
        return false;
      }
    }
    if (hasPeBound) {
      const pe = row.pe_ratio;
      if (pe === null || pe === undefined || !Number.isFinite(pe)) {
        return false;
      }
      if (filters.peMin !== undefined && pe < filters.peMin) {
        return false;
      }
      if (filters.peMax !== undefined && pe > filters.peMax) {
        return false;
      }
    }
    if (sentimentSet.size > 0) {
      if (!row.sentiment_trend || !sentimentSet.has(row.sentiment_trend)) {
        return false;
      }
    }
    if (query.length > 0) {
      if (!row.symbol.toLowerCase().includes(query)) {
        return false;
      }
    }
    return true;
  });

  const { id, desc } = filters.sort;
  const dir = desc ? -1 : 1;

  return filtered.sort((a, b) => {
    const va = getSortValue(a, id);
    const vb = getSortValue(b, id);
    const aNull = va === null;
    const bNull = vb === null;
    if (aNull && bNull) {
      return a.symbol.localeCompare(b.symbol);
    }
    if (aNull) return 1;
    if (bNull) return -1;

    let cmp = 0;
    if (typeof va === "string" && typeof vb === "string") {
      cmp = va.localeCompare(vb);
    } else {
      cmp = (va as number) - (vb as number);
    }
    if (cmp !== 0) {
      return cmp * dir;
    }
    return a.symbol.localeCompare(b.symbol);
  });
}

export function countActiveFilters(filters: ScreenerFilters): number {
  let count = 0;
  count += filters.sectors.length;
  count += filters.signals.length;
  count += filters.risks.length;
  count += filters.capBuckets.length;
  count += filters.sentiment.length;
  if (filters.peMin !== undefined || filters.peMax !== undefined) count += 1;
  if (filters.q && filters.q.trim().length > 0) count += 1;
  return count;
}

export function hasActiveFilters(filters: ScreenerFilters): boolean {
  return countActiveFilters(filters) > 0;
}

export function extractSectors(
  rows: readonly ScreenerUniverseItem[]
): string[] {
  const seen = new Set<string>();
  for (const row of rows) {
    if (row.sector) seen.add(row.sector);
  }
  return Array.from(seen).sort((a, b) => a.localeCompare(b));
}

export function computePeBounds(
  rows: readonly ScreenerUniverseItem[]
): { min: number; max: number } {
  let min = Infinity;
  let max = -Infinity;
  for (const row of rows) {
    const pe = row.pe_ratio;
    if (pe !== null && pe !== undefined && Number.isFinite(pe)) {
      if (pe < min) min = pe;
      if (pe > max) max = pe;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 100 };
  }
  return { min: Math.floor(min), max: Math.ceil(max) };
}
