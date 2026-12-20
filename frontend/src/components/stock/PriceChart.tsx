"use client";

import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  createChart,
  type CandlestickData,
  type HistogramData,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type MouseEventParams,
  type Time,
} from "lightweight-charts";
import { useTheme } from "next-themes";
import { useEffect, useMemo, useRef, useState } from "react";

import { GlassCard } from "@/components/motion/GlassCard";
import { Pulse } from "@/components/motion/Pulse";
import { applyTick, type OhlcBar } from "@/lib/apply-tick";
import { formatPrice } from "@/lib/format";
import { macd, rsi, sma } from "@/lib/indicators";
import { usePrice, useWsStatus } from "@/stores/price-store";
import type { components } from "@/types/api";

type OHLCVBar = components["schemas"]["OHLCVBar"];

interface PriceChartProps {
  bars: OHLCVBar[];
  symbol?: string;
  loggedIn?: boolean;
}

type RangeKey = "1M" | "3M" | "6M" | "1Y" | "ALL";

interface ChartDatum extends OhlcBar {
  ma20: number | null;
  ma50: number | null;
  ma200: number | null;
  macd: number | null;
  macdSignal: number | null;
  macdHist: number | null;
  rsi: number | null;
}

const RANGE_BUTTONS: ReadonlyArray<{
  key: RangeKey;
  label: string;
  months: number | null;
}> = [
  { key: "1M", label: "1M", months: 1 },
  { key: "3M", label: "3M", months: 3 },
  { key: "6M", label: "6M", months: 6 },
  { key: "1Y", label: "1Y", months: 12 },
  { key: "ALL", label: "ALL", months: null },
];

const IST_DATE_FMT = new Intl.DateTimeFormat("en-CA", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

const VOLUME_FMT = new Intl.NumberFormat("en-IN", {
  notation: "compact",
  maximumFractionDigits: 2,
});

function toIstDateString(raw: string): string | null {
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  return IST_DATE_FMT.format(parsed);
}

function readCssRgb(
  styles: CSSStyleDeclaration,
  varName: string,
  alpha?: number
): string {
  const raw = styles.getPropertyValue(varName).trim();
  const parts = raw ? raw.split(/\s+/) : ["148", "160", "184"];
  const r = parts[0] ?? "148";
  const g = parts[1] ?? "160";
  const b = parts[2] ?? "184";
  return alpha !== undefined
    ? `rgba(${r}, ${g}, ${b}, ${alpha})`
    : `rgb(${r}, ${g}, ${b})`;
}

function shiftDateMonths(isoDate: string, months: number): string {
  const [y, m, d] = isoDate.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1 - months, d));
  const yy = dt.getUTCFullYear();
  const mm = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const dd = String(dt.getUTCDate()).padStart(2, "0");
  return `${yy}-${mm}-${dd}`;
}

function normalizeOhlcBars(bars: OHLCVBar[]): OhlcBar[] {
  const byDate = new Map<string, OhlcBar>();

  for (const bar of bars) {
    const { open, high, low, close, volume, timestamp } = bar;
    if (
      open === null ||
      open === undefined ||
      !Number.isFinite(open) ||
      high === null ||
      high === undefined ||
      !Number.isFinite(high) ||
      low === null ||
      low === undefined ||
      !Number.isFinite(low) ||
      close === null ||
      close === undefined ||
      !Number.isFinite(close)
    ) {
      continue;
    }

    const istDate = toIstDateString(timestamp);
    if (!istDate) {
      continue;
    }

    byDate.set(istDate, {
      time: istDate,
      open,
      high,
      low,
      close,
      volume:
        volume !== null && volume !== undefined && Number.isFinite(volume)
          ? volume
          : 0,
    });
  }

  return Array.from(byDate.values()).sort((a, b) =>
    a.time.localeCompare(b.time)
  );
}

function enrichBars(bars: OhlcBar[]): ChartDatum[] {
  const closes = bars.map((b) => b.close);
  const ma20 = sma(closes, 20);
  const ma50 = sma(closes, 50);
  const ma200 = sma(closes, 200);
  const macdOut = macd(closes, 12, 26, 9);
  const rsiOut = rsi(closes, 14);

  return bars.map((b, i) => ({
    ...b,
    ma20: ma20[i],
    ma50: ma50[i],
    ma200: ma200[i],
    macd: macdOut.macd[i],
    macdSignal: macdOut.signal[i],
    macdHist: macdOut.hist[i],
    rsi: rsiOut[i],
  }));
}

function readPalette(isDark: boolean) {
  const styles = getComputedStyle(document.documentElement);
  return {
    text: readCssRgb(styles, "--muted"),
    border: readCssRgb(styles, "--border", isDark ? 0.55 : 0.7),
    grid: readCssRgb(styles, "--border", isDark ? 0.28 : 0.42),
    crosshair: readCssRgb(styles, "--accent", isDark ? 0.5 : 0.6),
    crosshairBg: readCssRgb(styles, "--card"),
    up: readCssRgb(styles, "--positive"),
    down: readCssRgb(styles, "--negative"),
    upVol: readCssRgb(styles, "--positive", isDark ? 0.34 : 0.4),
    downVol: readCssRgb(styles, "--negative", isDark ? 0.34 : 0.4),
    upHist: readCssRgb(styles, "--positive", isDark ? 0.55 : 0.6),
    downHist: readCssRgb(styles, "--negative", isDark ? 0.55 : 0.6),
    ma20: readCssRgb(styles, "--accent"),
    ma50: readCssRgb(styles, "--glow"),
    ma200: readCssRgb(styles, "--muted"),
    macdLine: readCssRgb(styles, "--accent"),
    macdSignal: readCssRgb(styles, "--glow"),
    rsiLine: readCssRgb(styles, "--foreground", isDark ? 0.9 : 0.85),
    rsiBandUp: readCssRgb(styles, "--negative", isDark ? 0.55 : 0.65),
    rsiBandDown: readCssRgb(styles, "--positive", isDark ? 0.55 : 0.65),
  };
}

function applyVisibleRange(
  chart: IChartApi,
  bars: OhlcBar[],
  range: RangeKey
): void {
  if (bars.length === 0) {
    return;
  }
  const first = bars[0].time;
  const last = bars[bars.length - 1].time;
  const spec = RANGE_BUTTONS.find((b) => b.key === range);

  try {
    if (!spec || spec.months === null) {
      chart.timeScale().setVisibleRange({
        from: first as Time,
        to: last as Time,
      });
    } else {
      const candidate = shiftDateMonths(last, spec.months);
      const from = candidate > first ? candidate : first;
      chart.timeScale().setVisibleRange({
        from: from as Time,
        to: last as Time,
      });
    }
  } catch {
    chart.timeScale().fitContent();
  }
}

function LiveStatusBadge({ loggedIn }: { loggedIn: boolean }) {
  const wsStatus = useWsStatus();

  if (!loggedIn || wsStatus === "auth_failed") {
    return (
      <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-border/80 bg-background/50 px-2.5 py-0.5 text-[11px] font-medium text-muted">
        Log in for live prices
      </span>
    );
  }

  if (wsStatus === "open") {
    return (
      <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-positive/40 bg-positive/[0.06] px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-positive dark:bg-positive/10">
        <Pulse colorClassName="bg-positive" />
        Live
      </span>
    );
  }

  return (
    <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-accent/40 bg-accent/[0.08] px-2.5 py-0.5 text-[11px] font-medium text-accent dark:bg-accent/10">
      Reconnecting...
    </span>
  );
}

export function PriceChart({
  bars,
  symbol = "",
  loggedIn = false,
}: PriceChartProps) {
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme !== "light";
  const liveTick = usePrice(symbol);

  const lastBarTime =
    bars.length > 0 ? (bars[bars.length - 1]?.timestamp ?? "") : "";
  const barsKey = `${symbol}:${bars.length}:${lastBarTime}`;

  const normalized = useMemo(() => {
    const clean = normalizeOhlcBars(bars);
    return { bars: clean, data: enrichBars(clean) };
    // Intentionally keyed by barsKey (symbol + length + last bar timestamp) so
    // router.refresh() returning a new array with identical data never resets zoom.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [barsKey]);
  const initialBars = normalized.bars;
  const initialData = normalized.data;

  const [range, setRange] = useState<RangeKey>("6M");
  const [showMa20, setShowMa20] = useState(true);
  const [showMa50, setShowMa50] = useState(true);
  const [showMa200, setShowMa200] = useState(false);
  const [showMacd, setShowMacd] = useState(true);
  const [showRsi, setShowRsi] = useState(true);
  const [hovered, setHovered] = useState<ChartDatum | null>(null);
  const [latestDatum, setLatestDatum] = useState<ChartDatum | null>(
    () => initialData[initialData.length - 1] ?? null
  );

  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const barsRef = useRef<OhlcBar[]>(initialBars);
  const byTimeRef = useRef<Map<string, ChartDatum>>(new Map());

  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const ma20Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ma50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const ma200Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const macdHistRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const macdLineRef = useRef<ISeriesApi<"Line"> | null>(null);
  const macdSignalRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsiRef = useRef<ISeriesApi<"Line"> | null>(null);
  const rsi70Ref = useRef<IPriceLine | null>(null);
  const rsi30Ref = useRef<IPriceLine | null>(null);

  // Create chart and call setData STRICTLY ONCE on initial load (StrictMode safe).
  useEffect(() => {
    const container = containerRef.current;
    if (!container || initialData.length === 0) {
      return;
    }

    barsRef.current = initialBars.slice();
    const lookup = new Map<string, ChartDatum>();
    for (const row of initialData) {
      lookup.set(row.time, row);
    }
    byTimeRef.current = lookup;
    setLatestDatum(initialData[initialData.length - 1] ?? null);

    const dark = document.documentElement.classList.contains("dark");
    const palette = readPalette(dark);

    const chart = createChart(container, {
      width: container.clientWidth || 600,
      height: container.clientHeight || 540,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: palette.text,
        fontFamily: "var(--font-geist-mono), ui-monospace, monospace",
        fontSize: 11,
        attributionLogo: false,
        panes: {
          separatorColor: palette.border,
          separatorHoverColor: palette.crosshair,
          enableResize: true,
        },
      },
      grid: {
        vertLines: { color: palette.grid },
        horzLines: { color: palette.grid },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: palette.crosshair,
          labelBackgroundColor: palette.crosshairBg,
        },
        horzLine: {
          color: palette.crosshair,
          labelBackgroundColor: palette.crosshairBg,
        },
      },
      rightPriceScale: {
        borderColor: palette.border,
      },
      timeScale: {
        borderColor: palette.border,
        timeVisible: false,
        // Auto-scroll new live bars only when scrolled to the right edge.
        shiftVisibleRangeOnNewBar: true,
      },
    });

    // Pane 0: Candlestick + Volume (~20%) + MA20/50/200
    const candleSeries = chart.addSeries(
      CandlestickSeries,
      {
        upColor: palette.up,
        downColor: palette.down,
        borderVisible: false,
        wickUpColor: palette.up,
        wickDownColor: palette.down,
      },
      0
    );
    candleSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.08, bottom: 0.24 },
    });

    const volumeSeries = chart.addSeries(
      HistogramSeries,
      {
        priceFormat: { type: "volume" },
        priceScaleId: "volume",
        lastValueVisible: false,
        priceLineVisible: false,
      },
      0
    );
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.8, bottom: 0 },
    });

    const ma20Series = chart.addSeries(
      LineSeries,
      {
        color: palette.ma20,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
      },
      0
    );
    const ma50Series = chart.addSeries(
      LineSeries,
      {
        color: palette.ma50,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
      },
      0
    );
    const ma200Series = chart.addSeries(
      LineSeries,
      {
        color: palette.ma200,
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        visible: false,
      },
      0
    );

    // Pane 1: MACD (histogram + macd line + signal line)
    const macdHistSeries = chart.addSeries(
      HistogramSeries,
      {
        priceLineVisible: false,
        lastValueVisible: false,
        base: 0,
      },
      1
    );
    const macdLineSeries = chart.addSeries(
      LineSeries,
      {
        color: palette.macdLine,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
      },
      1
    );
    const macdSignalSeries = chart.addSeries(
      LineSeries,
      {
        color: palette.macdSignal,
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
      },
      1
    );

    // Pane 2: RSI (14) with 30 / 70 reference price lines
    const rsiSeries = chart.addSeries(
      LineSeries,
      {
        color: palette.rsiLine,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: true,
      },
      2
    );
    rsiSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.1, bottom: 0.1 },
    });
    const rsi70 = rsiSeries.createPriceLine({
      price: 70,
      color: palette.rsiBandUp,
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: "",
    });
    const rsi30 = rsiSeries.createPriceLine({
      price: 30,
      color: palette.rsiBandDown,
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      axisLabelVisible: true,
      title: "",
    });

    // Relative pane heights: 60% / 20% / 20%
    const panes = chart.panes();
    panes[0]?.setStretchFactor(3);
    panes[1]?.setStretchFactor(1);
    panes[2]?.setStretchFactor(1);

    // One-time initial setData calls (never called again after init!)
    const candleData: CandlestickData<Time>[] = initialData.map((d) => ({
      time: d.time as Time,
      open: d.open,
      high: d.high,
      low: d.low,
      close: d.close,
    }));
    const volumeData: HistogramData<Time>[] = initialData.map((d) => ({
      time: d.time as Time,
      value: d.volume,
      color: d.close >= d.open ? palette.upVol : palette.downVol,
    }));

    candleSeries.setData(candleData);
    volumeSeries.setData(volumeData);
    ma20Series.setData(
      initialData
        .filter((d): d is ChartDatum & { ma20: number } => d.ma20 !== null)
        .map((d) => ({ time: d.time as Time, value: d.ma20 }))
    );
    ma50Series.setData(
      initialData
        .filter((d): d is ChartDatum & { ma50: number } => d.ma50 !== null)
        .map((d) => ({ time: d.time as Time, value: d.ma50 }))
    );
    ma200Series.setData(
      initialData
        .filter((d): d is ChartDatum & { ma200: number } => d.ma200 !== null)
        .map((d) => ({ time: d.time as Time, value: d.ma200 }))
    );
    macdHistSeries.setData(
      initialData
        .filter((d): d is ChartDatum & { macdHist: number } => d.macdHist !== null)
        .map((d) => ({
          time: d.time as Time,
          value: d.macdHist,
          color: d.macdHist >= 0 ? palette.upHist : palette.downHist,
        }))
    );
    macdLineSeries.setData(
      initialData
        .filter((d): d is ChartDatum & { macd: number } => d.macd !== null)
        .map((d) => ({ time: d.time as Time, value: d.macd }))
    );
    macdSignalSeries.setData(
      initialData
        .filter(
          (d): d is ChartDatum & { macdSignal: number } => d.macdSignal !== null
        )
        .map((d) => ({ time: d.time as Time, value: d.macdSignal }))
    );
    rsiSeries.setData(
      initialData
        .filter((d): d is ChartDatum & { rsi: number } => d.rsi !== null)
        .map((d) => ({ time: d.time as Time, value: d.rsi }))
    );

    // Apply default visible window once during init.
    applyVisibleRange(chart, initialBars, "6M");

    const handleCrosshairMove = (param: MouseEventParams<Time>) => {
      if (!param.time || typeof param.time !== "string") {
        setHovered(null);
        return;
      }
      setHovered(byTimeRef.current.get(param.time) ?? null);
    };
    chart.subscribeCrosshairMove(handleCrosshairMove);

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) {
        return;
      }
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) {
        chart.applyOptions({ width, height });
      }
    });
    ro.observe(container);

    chartRef.current = chart;
    candleRef.current = candleSeries;
    volumeRef.current = volumeSeries;
    ma20Ref.current = ma20Series;
    ma50Ref.current = ma50Series;
    ma200Ref.current = ma200Series;
    macdHistRef.current = macdHistSeries;
    macdLineRef.current = macdLineSeries;
    macdSignalRef.current = macdSignalSeries;
    rsiRef.current = rsiSeries;
    rsi70Ref.current = rsi70;
    rsi30Ref.current = rsi30;

    return () => {
      ro.disconnect();
      chart.unsubscribeCrosshairMove(handleCrosshairMove);
      chart.remove();
      chartRef.current = null;
      candleRef.current = null;
      volumeRef.current = null;
      ma20Ref.current = null;
      ma50Ref.current = null;
      ma200Ref.current = null;
      macdHistRef.current = null;
      macdLineRef.current = null;
      macdSignalRef.current = null;
      rsiRef.current = null;
      rsi70Ref.current = null;
      rsi30Ref.current = null;
    };
  }, [initialBars, initialData]);

  // Toggle MA line visibility without touching data or viewport.
  useEffect(() => {
    ma20Ref.current?.applyOptions({ visible: showMa20 });
    ma50Ref.current?.applyOptions({ visible: showMa50 });
    ma200Ref.current?.applyOptions({ visible: showMa200 });
  }, [showMa20, showMa50, showMa200, initialData]);

  // Toggle MACD and RSI panes via v5 pane.setVisible (zero setData / zoom reset).
  useEffect(() => {
    const panes = chartRef.current?.panes();
    if (!panes) {
      return;
    }
    panes[1]?.setVisible(showMacd);
    panes[2]?.setVisible(showRsi);
  }, [showMacd, showRsi, initialData]);

  // Sync CSS variable colours on theme switch via applyOptions ONLY (no setData).
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) {
      return;
    }

    const applyThemePalette = () => {
      const dark = document.documentElement.classList.contains("dark");
      const palette = readPalette(dark);
      chart.applyOptions({
        layout: {
          textColor: palette.text,
          panes: {
            separatorColor: palette.border,
            separatorHoverColor: palette.crosshair,
          },
        },
        grid: {
          vertLines: { color: palette.grid },
          horzLines: { color: palette.grid },
        },
        crosshair: {
          vertLine: {
            color: palette.crosshair,
            labelBackgroundColor: palette.crosshairBg,
          },
          horzLine: {
            color: palette.crosshair,
            labelBackgroundColor: palette.crosshairBg,
          },
        },
        rightPriceScale: { borderColor: palette.border },
        timeScale: { borderColor: palette.border },
      });
      candleRef.current?.applyOptions({
        upColor: palette.up,
        downColor: palette.down,
        wickUpColor: palette.up,
        wickDownColor: palette.down,
      });
      ma20Ref.current?.applyOptions({ color: palette.ma20 });
      ma50Ref.current?.applyOptions({ color: palette.ma50 });
      ma200Ref.current?.applyOptions({ color: palette.ma200 });
      macdLineRef.current?.applyOptions({ color: palette.macdLine });
      macdSignalRef.current?.applyOptions({ color: palette.macdSignal });
      rsiRef.current?.applyOptions({ color: palette.rsiLine });
      rsi70Ref.current?.applyOptions({ color: palette.rsiBandUp });
      rsi30Ref.current?.applyOptions({ color: palette.rsiBandDown });
    };

    const rafId = window.requestAnimationFrame(applyThemePalette);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [isDark]);

  // Incremental live tick updates via series.update() ONLY (never setData, never setVisibleRange).
  useEffect(() => {
    if (!symbol || !liveTick || !chartRef.current || !candleRef.current) {
      return;
    }

    const nowIst = IST_DATE_FMT.format(new Date());
    const result = applyTick(barsRef.current, liveTick, nowIst);
    if (result.changedIndex === -1) {
      return;
    }

    barsRef.current = result.bars;
    const bar = result.bars[result.changedIndex];
    const timeKey = bar.time as Time;
    const dark = document.documentElement.classList.contains("dark");
    const palette = readPalette(dark);

    candleRef.current.update({
      time: timeKey,
      open: bar.open,
      high: bar.high,
      low: bar.low,
      close: bar.close,
    });
    volumeRef.current?.update({
      time: timeKey,
      value: bar.volume,
      color: bar.close >= bar.open ? palette.upVol : palette.downVol,
    });

    const closes = result.bars.map((b) => b.close);
    const lastMa20 = sma(closes.slice(-20), 20).at(-1) ?? null;
    const lastMa50 = sma(closes.slice(-50), 50).at(-1) ?? null;
    const lastMa200 = sma(closes.slice(-200), 200).at(-1) ?? null;
    const macdOut = macd(closes, 12, 26, 9);
    const lastMacd = macdOut.macd.at(-1) ?? null;
    const lastSignal = macdOut.signal.at(-1) ?? null;
    const lastHist = macdOut.hist.at(-1) ?? null;
    const lastRsi = rsi(closes, 14).at(-1) ?? null;

    if (lastMa20 !== null) {
      ma20Ref.current?.update({ time: timeKey, value: lastMa20 });
    }
    if (lastMa50 !== null) {
      ma50Ref.current?.update({ time: timeKey, value: lastMa50 });
    }
    if (lastMa200 !== null) {
      ma200Ref.current?.update({ time: timeKey, value: lastMa200 });
    }
    if (lastHist !== null) {
      macdHistRef.current?.update({
        time: timeKey,
        value: lastHist,
        color: lastHist >= 0 ? palette.upHist : palette.downHist,
      });
    }
    if (lastMacd !== null) {
      macdLineRef.current?.update({ time: timeKey, value: lastMacd });
    }
    if (lastSignal !== null) {
      macdSignalRef.current?.update({ time: timeKey, value: lastSignal });
    }
    if (lastRsi !== null) {
      rsiRef.current?.update({ time: timeKey, value: lastRsi });
    }

    const updatedDatum: ChartDatum = {
      ...bar,
      ma20: lastMa20,
      ma50: lastMa50,
      ma200: lastMa200,
      macd: lastMacd,
      macdSignal: lastSignal,
      macdHist: lastHist,
      rsi: lastRsi,
    };
    byTimeRef.current.set(bar.time, updatedDatum);
    setLatestDatum(updatedDatum);
  }, [liveTick, symbol]);

  const handleRangeClick = (nextRange: RangeKey) => {
    setRange(nextRange);
    if (chartRef.current) {
      applyVisibleRange(chartRef.current, barsRef.current, nextRange);
    }
  };

  if (initialData.length === 0) {
    return (
      <GlassCard className="p-6 text-sm text-muted">
        Historical OHLCV bars are not available for this stock yet.
      </GlassCard>
    );
  }

  const active = hovered ?? latestDatum ?? initialData[initialData.length - 1];
  const isBarUp = active.close >= active.open;

  return (
    <GlassCard className="p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div
            role="group"
            aria-label="Chart date range"
            className="inline-flex items-center gap-1 rounded-full border border-border/70 bg-background/50 p-1"
          >
            {RANGE_BUTTONS.map(({ key, label }) => {
              const selected = range === key;
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => handleRangeClick(key)}
                  className={`rounded-full px-2.5 py-1 font-mono text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                    selected
                      ? "bg-accent text-accent-foreground shadow-sm"
                      : "text-muted hover:text-foreground"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
          <LiveStatusBadge loggedIn={loggedIn} />
        </div>

        <div
          role="group"
          aria-label="Indicators and sub-panes"
          className="flex flex-wrap items-center gap-1.5"
        >
          <IndicatorToggle
            label="MA20"
            active={showMa20}
            swatchClass="bg-accent"
            onToggle={() => setShowMa20((prev) => !prev)}
          />
          <IndicatorToggle
            label="MA50"
            active={showMa50}
            swatchClass="bg-glow"
            onToggle={() => setShowMa50((prev) => !prev)}
          />
          <IndicatorToggle
            label="MA200"
            active={showMa200}
            swatchClass="bg-muted"
            dashed
            onToggle={() => setShowMa200((prev) => !prev)}
          />
          <span className="mx-0.5 h-4 w-px bg-border/70" aria-hidden="true" />
          <IndicatorToggle
            label="MACD"
            active={showMacd}
            swatchClass="bg-accent"
            onToggle={() => setShowMacd((prev) => !prev)}
          />
          <IndicatorToggle
            label="RSI"
            active={showRsi}
            swatchClass="bg-foreground/80"
            onToggle={() => setShowRsi((prev) => !prev)}
          />
        </div>
      </div>

      {/* Crosshair OHLC + Volume + MA + MACD + RSI readout in a calm glass strip */}
      <div
        aria-live="polite"
        className="glass-card-border relative mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-xl bg-background/55 px-3 py-2 font-mono text-[11px] tabular-nums backdrop-blur-md"
      >
        <span className="text-muted">{active.time}</span>
        <span>
          <span className="text-muted">O </span>
          <span className="text-foreground">{formatPrice(active.open)}</span>
        </span>
        <span>
          <span className="text-muted">H </span>
          <span className="text-foreground">{formatPrice(active.high)}</span>
        </span>
        <span>
          <span className="text-muted">L </span>
          <span className="text-foreground">{formatPrice(active.low)}</span>
        </span>
        <span>
          <span className="text-muted">C </span>
          <span className={isBarUp ? "text-positive" : "text-negative"}>
            {formatPrice(active.close)}
          </span>
        </span>
        <span>
          <span className="text-muted">Vol </span>
          <span className="text-foreground">
            {VOLUME_FMT.format(active.volume)}
          </span>
        </span>
        {showMa20 && active.ma20 !== null && (
          <span className="text-accent">MA20 {formatPrice(active.ma20)}</span>
        )}
        {showMa50 && active.ma50 !== null && (
          <span className="text-violet-700 dark:text-violet-300">
            MA50 {formatPrice(active.ma50)}
          </span>
        )}
        {showMa200 && active.ma200 !== null && (
          <span className="text-muted">MA200 {formatPrice(active.ma200)}</span>
        )}
        {showMacd && active.macd !== null && (
          <span className="text-accent">
            MACD {active.macd.toFixed(2)}
            {active.macdSignal !== null ? ` / ${active.macdSignal.toFixed(2)}` : ""}
            {active.macdHist !== null ? (
              <span
                className={
                  active.macdHist >= 0 ? "text-positive" : "text-negative"
                }
              >
                {` (${active.macdHist >= 0 ? "+" : ""}${active.macdHist.toFixed(2)})`}
              </span>
            ) : null}
          </span>
        )}
        {showRsi && active.rsi !== null && (
          <span className="text-foreground">
            RSI {active.rsi.toFixed(1)}
          </span>
        )}
      </div>

      <div
        ref={containerRef}
        role="img"
        aria-label="Daily candlestick price chart with volume, moving averages, MACD, and RSI panes"
        className="mt-3 h-[540px] w-full overflow-hidden rounded-xl sm:h-[600px]"
      />
    </GlassCard>
  );
}

function IndicatorToggle({
  label,
  active,
  swatchClass,
  dashed = false,
  onToggle,
}: {
  label: string;
  active: boolean;
  swatchClass: string;
  dashed?: boolean;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onToggle}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
        active
          ? "border-border bg-card/90 text-foreground"
          : "border-border/50 bg-transparent text-muted opacity-70 hover:opacity-100"
      }`}
    >
      <span
        aria-hidden="true"
        className={`h-0.5 w-3 rounded-full ${swatchClass} ${
          dashed ? "opacity-80" : ""
        }`}
      />
      <span>{label}</span>
    </button>
  );
}
