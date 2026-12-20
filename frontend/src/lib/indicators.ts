/**
 * Pure technical indicator helpers (zero dependencies).
 * Every function returns arrays aligned to `values` with `null` for warm-up
 * positions and invalid windows.
 */

export interface MacdResult {
  macd: Array<number | null>;
  signal: Array<number | null>;
  hist: Array<number | null>;
}

/**
 * Simple Moving Average (SMA) aligned to `values`.
 * Leading warm-up positions (and windows containing null/undefined/non-finite
 * inputs) yield `null`.
 */
export function sma(
  values: ReadonlyArray<number | null | undefined>,
  period: number
): Array<number | null> {
  const len = values.length;
  if (len === 0) {
    return [];
  }
  if (!Number.isInteger(period) || period <= 0 || period > len) {
    return values.map(() => null);
  }

  const out: Array<number | null> = new Array(len).fill(null);

  for (let i = period - 1; i < len; i++) {
    let sum = 0;
    let valid = true;
    for (let j = i - period + 1; j <= i; j++) {
      const v = values[j];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        valid = false;
        break;
      }
      sum += v;
    }
    if (valid) {
      out[i] = sum / period;
    }
  }

  return out;
}

/**
 * Exponential Moving Average (EMA) seeded with the SMA of the first `period`
 * valid (consecutive) entries, then smoothed with `k = 2 / (period + 1)`.
 * Leading warm-up positions yield `null`.
 */
export function ema(
  values: ReadonlyArray<number | null | undefined>,
  period: number
): Array<number | null> {
  const len = values.length;
  if (len === 0) {
    return [];
  }
  if (!Number.isInteger(period) || period <= 0 || period > len) {
    return values.map(() => null);
  }

  const out: Array<number | null> = new Array(len).fill(null);
  const k = 2 / (period + 1);

  let runCount = 0;
  let runSum = 0;
  let seedIdx = -1;

  for (let i = 0; i < len; i++) {
    const v = values[i];
    if (v === null || v === undefined || !Number.isFinite(v)) {
      runCount = 0;
      runSum = 0;
      continue;
    }
    runCount += 1;
    runSum += v;
    if (runCount === period) {
      seedIdx = i;
      out[i] = runSum / period;
      break;
    }
  }

  if (seedIdx === -1) {
    return out;
  }

  let prev = out[seedIdx] as number;
  for (let i = seedIdx + 1; i < len; i++) {
    const v = values[i];
    if (v === null || v === undefined || !Number.isFinite(v)) {
      out[i] = null;
      continue;
    }
    prev = v * k + prev * (1 - k);
    out[i] = prev;
  }

  return out;
}

/**
 * Moving Average Convergence Divergence (MACD).
 * Defaults to standard `(12, 26, 9)` periods.
 */
export function macd(
  values: ReadonlyArray<number | null | undefined>,
  fastPeriod = 12,
  slowPeriod = 26,
  signalPeriod = 9
): MacdResult {
  const len = values.length;
  if (len === 0) {
    return { macd: [], signal: [], hist: [] };
  }

  const fast = ema(values, fastPeriod);
  const slow = ema(values, slowPeriod);
  const macdLine: Array<number | null> = new Array(len).fill(null);

  for (let i = 0; i < len; i++) {
    const f = fast[i];
    const s = slow[i];
    if (f !== null && s !== null) {
      macdLine[i] = f - s;
    }
  }

  const signalLine = ema(macdLine, signalPeriod);
  const histLine: Array<number | null> = new Array(len).fill(null);

  for (let i = 0; i < len; i++) {
    const m = macdLine[i];
    const sig = signalLine[i];
    if (m !== null && sig !== null) {
      histLine[i] = m - sig;
    }
  }

  return { macd: macdLine, signal: signalLine, hist: histLine };
}

function rsiFromAverages(avgGain: number, avgLoss: number): number {
  if (avgGain === 0 && avgLoss === 0) {
    return 50;
  }
  if (avgLoss === 0) {
    return 100;
  }
  if (avgGain === 0) {
    return 0;
  }
  const rs = avgGain / avgLoss;
  return 100 - 100 / (1 + rs);
}

/**
 * Relative Strength Index (RSI) using Wilder's smoothing.
 * First average gain/loss is the simple mean of the first `period` price
 * changes (yielding `period` leading `null` warm-up values); subsequent steps
 * use `prev * (period - 1) / period + current / period`.
 *
 * Constant series (`avgGain === 0 && avgLoss === 0`) returns neutral `50`.
 */
export function rsi(
  values: ReadonlyArray<number | null | undefined>,
  period = 14
): Array<number | null> {
  const len = values.length;
  if (len === 0) {
    return [];
  }
  if (!Number.isInteger(period) || period <= 0 || len <= period) {
    return values.map(() => null);
  }

  const out: Array<number | null> = new Array(len).fill(null);

  // Need `period` consecutive finite price changes starting from index 1.
  let runGains = 0;
  let runLosses = 0;
  let runCount = 0;
  let seedIdx = -1;

  for (let i = 1; i < len; i++) {
    const prev = values[i - 1];
    const curr = values[i];
    if (
      prev === null ||
      prev === undefined ||
      !Number.isFinite(prev) ||
      curr === null ||
      curr === undefined ||
      !Number.isFinite(curr)
    ) {
      runGains = 0;
      runLosses = 0;
      runCount = 0;
      continue;
    }

    const delta = curr - prev;
    runGains += delta > 0 ? delta : 0;
    runLosses += delta < 0 ? -delta : 0;
    runCount += 1;

    if (runCount === period) {
      seedIdx = i;
      break;
    }
  }

  if (seedIdx === -1) {
    return out;
  }

  let avgGain = runGains / period;
  let avgLoss = runLosses / period;
  out[seedIdx] = rsiFromAverages(avgGain, avgLoss);

  for (let i = seedIdx + 1; i < len; i++) {
    const prev = values[i - 1];
    const curr = values[i];
    if (
      prev === null ||
      prev === undefined ||
      !Number.isFinite(prev) ||
      curr === null ||
      curr === undefined ||
      !Number.isFinite(curr)
    ) {
      out[i] = null;
      continue;
    }
    const delta = curr - prev;
    const gain = delta > 0 ? delta : 0;
    const loss = delta < 0 ? -delta : 0;
    avgGain = (avgGain * (period - 1) + gain) / period;
    avgLoss = (avgLoss * (period - 1) + loss) / period;
    out[i] = rsiFromAverages(avgGain, avgLoss);
  }

  return out;
}
