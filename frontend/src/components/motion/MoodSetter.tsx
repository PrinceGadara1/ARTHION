"use client";

import { useEffect } from "react";

interface MoodSetterProps {
  /** Market mood: 0 = neutral, 1 = up (mint), -1 = down (coral). */
  mood: number;
}

export function MoodSetter({ mood }: MoodSetterProps) {
  useEffect(() => {
    const clamped = Math.max(-1, Math.min(1, Number.isFinite(mood) ? mood : 0));
    document.documentElement.style.setProperty("--mood", String(clamped));
  }, [mood]);

  useEffect(() => {
    return () => {
      document.documentElement.style.setProperty("--mood", "0");
    };
  }, []);

  return null;
}
