import {
  hierarchy,
  treemap,
  treemapSquarify,
  type HierarchyRectangularNode,
} from "d3-hierarchy";

import type { components } from "@/types/api";

export type ScreenerUniverseItem = components["schemas"]["ScreenerUniverseItem"];

export interface TreemapSectorRect {
  sector: string;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface TreemapTile {
  symbol: string;
  sector: string;
  x: number;
  y: number;
  width: number;
  height: number;
  close: number | null;
  dayChangePct: number | null;
  marketCap: number | null;
  usedFallbackWeight: boolean;
}

export interface TreemapLayout {
  sectors: TreemapSectorRect[];
  tiles: TreemapTile[];
  usedEqualFallback: boolean;
}

export interface TreemapOptions {
  paddingTop?: number;
  paddingOuter?: number;
  paddingInner?: number;
}

interface TreeStockNode {
  kind: "stock";
  stock: ScreenerUniverseItem;
  sector: string;
  weight: number;
  usedFallbackWeight: boolean;
}

interface TreeSectorNode {
  kind: "sector";
  name: string;
  children: TreeStockNode[];
}

interface TreeRootNode {
  kind: "root";
  name: string;
  children: TreeSectorNode[];
}

type TreeDatum = TreeRootNode | TreeSectorNode | TreeStockNode;

function isPositiveFinite(val: number | null | undefined): val is number {
  return typeof val === "number" && Number.isFinite(val) && val > 0;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid];
  }
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Pure squarified treemap layout grouped by sector.
 * - Tile area is proportional to `market_cap`.
 * - If every row has a null/non-positive `market_cap`, falls back to equal weights.
 * - If only a subset of rows are missing `market_cap`, substitutes the positive
 *   median so valid caps keep exact relative proportions without 0-area tiles.
 */
export function buildTreemap(
  rows: readonly ScreenerUniverseItem[],
  width: number,
  height: number,
  options: TreemapOptions = {}
): TreemapLayout {
  if (
    rows.length === 0 ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return { sectors: [], tiles: [], usedEqualFallback: false };
  }

  const positiveCaps = rows
    .map((r) => r.market_cap)
    .filter((cap): cap is number => isPositiveFinite(cap));

  const usedEqualFallback = positiveCaps.length === 0;
  const fallbackCap = usedEqualFallback ? 1 : median(positiveCaps);

  const grouped = new Map<string, TreeStockNode[]>();
  for (const row of rows) {
    const sector = row.sector?.trim() || "Other";
    const cap = row.market_cap;
    const validCap = isPositiveFinite(cap);
    const weight = isPositiveFinite(cap) ? cap : fallbackCap;
    const node: TreeStockNode = {
      kind: "stock",
      stock: row,
      sector,
      weight,
      usedFallbackWeight: !validCap,
    };
    const bucket = grouped.get(sector);
    if (bucket) {
      bucket.push(node);
    } else {
      grouped.set(sector, [node]);
    }
  }

  const sectorChildren: TreeSectorNode[] = Array.from(grouped.entries()).map(
    ([name, children]) => ({
      kind: "sector",
      name,
      children,
    })
  );

  const rootData: TreeRootNode = {
    kind: "root",
    name: "NIFTY 50",
    children: sectorChildren,
  };

  const root = hierarchy<TreeDatum>(rootData)
    .sum((d) => (d.kind === "stock" ? d.weight : 0))
    .sort((a, b) => (b.value ?? 0) - (a.value ?? 0));

  const paddingTop = options.paddingTop ?? 18;
  const paddingOuter = options.paddingOuter ?? 3;
  const paddingInner = options.paddingInner ?? 2;

  const layout = treemap<TreeDatum>()
    .tile(treemapSquarify)
    .size([width, height])
    .paddingOuter(paddingOuter)
    .paddingInner(paddingInner)
    .paddingTop((node) => (node.depth === 1 ? paddingTop : 0));

  const positioned = layout(root);

  const sectors: TreemapSectorRect[] = [];
  const tiles: TreemapTile[] = [];

  for (const child of positioned.children ?? []) {
    if (child.data.kind !== "sector") continue;
    const sRect = child as HierarchyRectangularNode<TreeDatum>;
    sectors.push({
      sector: child.data.name,
      x: sRect.x0,
      y: sRect.y0,
      width: Math.max(0, sRect.x1 - sRect.x0),
      height: Math.max(0, sRect.y1 - sRect.y0),
    });
  }

  for (const leaf of positioned.leaves()) {
    if (leaf.data.kind !== "stock") continue;
    const stock = leaf.data.stock;
    tiles.push({
      symbol: stock.symbol,
      sector: leaf.data.sector,
      x: leaf.x0,
      y: leaf.y0,
      width: Math.max(0, leaf.x1 - leaf.x0),
      height: Math.max(0, leaf.y1 - leaf.y0),
      close:
        typeof stock.close === "number" && Number.isFinite(stock.close)
          ? stock.close
          : null,
      dayChangePct:
        typeof stock.day_change_pct === "number" &&
        Number.isFinite(stock.day_change_pct)
          ? stock.day_change_pct
          : null,
      marketCap: isPositiveFinite(stock.market_cap) ? stock.market_cap : null,
      usedFallbackWeight: leaf.data.usedFallbackWeight,
    });
  }

  return { sectors, tiles, usedEqualFallback };
}
