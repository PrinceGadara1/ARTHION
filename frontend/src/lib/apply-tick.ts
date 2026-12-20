export interface OhlcBar {
  time: string; // "YYYY-MM-DD" in IST
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface LiveTick {
  price: number;
  ts?: string | null;
}

export interface ApplyTickResult {
  bars: OhlcBar[];
  changedIndex: number;
  isNewBar: boolean;
}

const IST_DATE_FMT = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

const DATE_ONLY_RE = /^\d{4}-\d{2}-\d{2}$/;

function toIstDateKey(raw: string | null | undefined): string | null {
  if (!raw) {
    return null;
  }
  const trimmed = raw.trim();
  if (DATE_ONLY_RE.test(trimmed)) {
    return trimmed;
  }
  const parsed = new Date(trimmed);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  return IST_DATE_FMT.format(parsed);
}

/**
 * Pure reducer that applies a live price tick to an ascending array of IST
 * daily OHLC bars without mutating inputs.
 *
 * - Same IST date as last bar: updates `close`, `high = max`, `low = min`.
 * - Later IST date than last bar: appends a new bar with `O=H=L=C=price`, `volume=0`.
 * - Older date, invalid date, or non-finite price: ignored (`changedIndex: -1`).
 */
export function applyTick(
  bars: ReadonlyArray<OhlcBar>,
  tick: LiveTick,
  nowIst: string
): ApplyTickResult {
  if (
    !tick ||
    typeof tick.price !== "number" ||
    !Number.isFinite(tick.price)
  ) {
    return { bars: bars as OhlcBar[], changedIndex: -1, isNewBar: false };
  }

  const tickDate = toIstDateKey(tick.ts) ?? toIstDateKey(nowIst);
  if (!tickDate) {
    return { bars: bars as OhlcBar[], changedIndex: -1, isNewBar: false };
  }

  const price = tick.price;

  if (bars.length === 0) {
    return {
      bars: [
        {
          time: tickDate,
          open: price,
          high: price,
          low: price,
          close: price,
          volume: 0,
        },
      ],
      changedIndex: 0,
      isNewBar: true,
    };
  }

  const lastIdx = bars.length - 1;
  const last = bars[lastIdx];

  if (tickDate < last.time) {
    return { bars: bars as OhlcBar[], changedIndex: -1, isNewBar: false };
  }

  if (tickDate === last.time) {
    const updated: OhlcBar = {
      ...last,
      close: price,
      high: Math.max(last.high, price),
      low: Math.min(last.low, price),
    };
    const next = bars.slice();
    next[lastIdx] = updated;
    return { bars: next, changedIndex: lastIdx, isNewBar: false };
  }

  const appended: OhlcBar = {
    time: tickDate,
    open: price,
    high: price,
    low: price,
    close: price,
    volume: 0,
  };
  return {
    bars: [...bars, appended],
    changedIndex: bars.length,
    isNewBar: true,
  };
}
