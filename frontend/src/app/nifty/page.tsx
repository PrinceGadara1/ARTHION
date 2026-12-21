import type { Metadata } from "next";

import { GlassCard } from "@/components/motion";
import { MacroSection } from "@/components/nifty/MacroSection";
import { NiftyPredictionHero } from "@/components/nifty/NiftyPredictionHero";
import { NiftyTreemap } from "@/components/nifty/NiftyTreemap";
import { apiFetch } from "@/lib/api";
import type { components } from "@/types/api";

type NiftyPredictionResponse = components["schemas"]["NiftyPredictionResponse"];
type NiftyMacroResponse = components["schemas"]["NiftyMacroResponse"];
type ScreenerUniverseResponse = components["schemas"]["ScreenerUniverseResponse"];

export const metadata: Metadata = {
  title: "NIFTY Prediction & Macro | StockX",
  description:
    "Next-day NIFTY 50 direction probability, ensemble spread, SHAP drivers, global macro factor sparklines, FII/DII flows, and market-cap treemap.",
};

export default async function NiftyPage() {
  const [prediction, macro, universe] = await Promise.all([
    apiFetch<NiftyPredictionResponse>("/nifty/prediction", {
      revalidate: 300,
    }).catch(() => null),
    apiFetch<NiftyMacroResponse>("/nifty/macro", {
      revalidate: 300,
    }).catch(() => null),
    apiFetch<ScreenerUniverseResponse>("/screener/universe", {
      revalidate: 300,
    }).catch(() => null),
  ]);

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      {prediction ? (
        <NiftyPredictionHero prediction={prediction} />
      ) : (
        <GlassCard className="p-6 text-sm text-muted">
          NIFTY 50 prediction is temporarily unavailable. Please check back shortly.
        </GlassCard>
      )}

      <MacroSection macro={macro} />

      <NiftyTreemap stocks={universe?.stocks ?? null} />
    </div>
  );
}
