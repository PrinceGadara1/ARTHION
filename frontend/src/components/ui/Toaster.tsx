"use client";

import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import { m, useReducedMotion } from "motion/react";
import { useEffect } from "react";

import { useToastStore, type ToastItem } from "@/lib/toast-store";

function ToastCard({ item }: { item: ToastItem }) {
  const dismiss = useToastStore((state) => state.dismiss);
  const prefersReduced = useReducedMotion();

  useEffect(() => {
    const timer = globalThis.setTimeout(() => {
      dismiss(item.id);
    }, item.durationMs);
    return () => {
      globalThis.clearTimeout(timer);
    };
  }, [dismiss, item.durationMs, item.id]);

  const isError = item.variant === "error";
  const isSuccess = item.variant === "success";
  const Icon = isError ? AlertCircle : isSuccess ? CheckCircle2 : Info;
  const toneClass = isError
    ? "border-negative/45 bg-card/95 text-foreground"
    : isSuccess
      ? "border-positive/45 bg-card/95 text-foreground"
      : "border-accent/45 bg-card/95 text-foreground";
  const iconTone = isError
    ? "text-negative"
    : isSuccess
      ? "text-positive"
      : "text-accent";

  const content = (
    <div
      role={isError ? "alert" : "status"}
      aria-live={isError ? "assertive" : "polite"}
      className={`pointer-events-auto flex w-full max-w-sm items-start gap-2.5 rounded-2xl border px-4 py-3 text-sm shadow-xl shadow-black/25 backdrop-blur-xl dark:shadow-black/55 ${toneClass}`}
    >
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${iconTone}`} aria-hidden="true" />
      <p className="min-w-0 flex-1 leading-snug">{item.message}</p>
      <button
        type="button"
        onClick={() => dismiss(item.id)}
        aria-label="Dismiss notification"
        className="shrink-0 rounded-full p-0.5 text-muted transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
      >
        <X className="h-4 w-4" aria-hidden="true" />
      </button>
    </div>
  );

  if (prefersReduced) {
    return content;
  }

  return (
    <m.div
      initial={{ opacity: 0, y: 12, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
    >
      {content}
    </m.div>
  );
}

export function Toaster() {
  const toasts = useToastStore((state) => state.toasts);

  if (toasts.length === 0) {
    return null;
  }

  return (
    <div
      role="region"
      aria-label="Notifications"
      className="pointer-events-none fixed bottom-24 right-4 z-50 flex flex-col items-end gap-2 sm:right-6 md:bottom-6"
    >
      {toasts.map((item) => (
        <ToastCard key={item.id} item={item} />
      ))}
    </div>
  );
}
