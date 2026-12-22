"use client";

import dynamic from "next/dynamic";
import { useEffect, useState } from "react";

const DynamicAmbientBackground = dynamic(
  () => import("./AmbientBackground").then((mod) => mod.AmbientBackground),
  { ssr: false }
);

/**
 * Defers the decorative AmbientBackground (and its blur/grain/spotlight work)
 * until after the browser is idle so it stays off the FCP/LCP critical path.
 */
export function AmbientBackgroundLoader() {
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const onIdle = () => setReady(true);

    if (typeof window !== "undefined" && "requestIdleCallback" in window) {
      const id = window.requestIdleCallback(onIdle, { timeout: 1500 });
      return () => {
        window.cancelIdleCallback(id);
      };
    }

    const timer = globalThis.setTimeout(onIdle, 250);
    return () => {
      globalThis.clearTimeout(timer);
    };
  }, []);

  return ready ? <DynamicAmbientBackground /> : null;
}
