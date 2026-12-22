"use client";

import {
  ArrowDownRight,
  ArrowUpRight,
  Bell,
  X,
} from "lucide-react";
import Link from "next/link";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { createPortal } from "react-dom";

import { useCreateAlert } from "@/lib/alerts/hooks";
import { getAlertPriceBounds, validateAlertPrice } from "@/lib/alerts/validation";
import {
  getExistingSubscription,
  getPermissionState,
  isPushSupported,
} from "@/lib/push/client";

interface SetAlertButtonProps {
  symbol: string;
  loggedIn: boolean;
  lastClose: number | null;
}

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function SetAlertButton({
  symbol,
  loggedIn,
  lastClose,
}: SetAlertButtonProps) {
  const triggerRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);

  const titleId = useId();
  const descId = useId();
  const inputId = useId();
  const errorId = useId();

  const [open, setOpen] = useState(false);
  const [direction, setDirection] = useState<"above" | "below">("above");
  const [priceInput, setPriceInput] = useState("");
  const [errorText, setErrorText] = useState<string | null>(null);
  const [showPushNudge, setShowPushNudge] = useState(false);

  const createAlert = useCreateAlert();
  const bounds = getAlertPriceBounds(lastClose);

  function closeModal() {
    setOpen(false);
    setErrorText(null);
  }

  function openModal() {
    if (lastClose === null || !Number.isFinite(lastClose) || lastClose <= 0) {
      return;
    }
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    setDirection("above");
    setPriceInput(lastClose.toFixed(2));
    setErrorText(null);
    setOpen(true);
  }

  useEffect(() => {
    if (!open) {
      if (wasOpenRef.current) {
        wasOpenRef.current = false;
        const restoreTarget = triggerRef.current ?? previousFocusRef.current;
        restoreTarget?.focus();
      }
      return;
    }

    wasOpenRef.current = true;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const focusTimer = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setOpen(false);
        setErrorText(null);
        return;
      }

      if (event.key !== "Tab" || !dialogRef.current) {
        return;
      }

      const focusables = Array.from(
        dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
      ).filter((el) => el.offsetParent !== null);

      if (focusables.length === 0) {
        event.preventDefault();
        return;
      }

      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;

      if (event.shiftKey) {
        if (!active || !dialogRef.current.contains(active) || active === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!active || !dialogRef.current.contains(active) || active === last) {
        event.preventDefault();
        first.focus();
      }
    }

    document.addEventListener("keydown", handleKeyDown);

    return () => {
      window.cancelAnimationFrame(focusTimer);
      document.removeEventListener("keydown", handleKeyDown);
      document.body.style.overflow = prevOverflow;
    };
  }, [open]);

  useEffect(() => {
    if (!open) {
      return;
    }
    let active = true;

    async function checkPushState() {
      if (!isPushSupported() || getPermissionState() !== "granted") {
        if (active) {
          setShowPushNudge(true);
        }
        return;
      }
      try {
        const sub = await getExistingSubscription();
        if (active) {
          setShowPushNudge(sub === null);
        }
      } catch {
        if (active) {
          setShowPushNudge(true);
        }
      }
    }

    void checkPushState();

    return () => {
      active = false;
    };
  }, [open]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (createAlert.isPending) {
      return;
    }

    const validation = validateAlertPrice(priceInput, lastClose);
    if (!validation.ok) {
      setErrorText(validation.error);
      inputRef.current?.focus();
      return;
    }

    setErrorText(null);
    try {
      await createAlert.mutateAsync({
        symbol,
        direction,
        target_price: validation.value,
      });
      closeModal();
    } catch (err) {
      setErrorText(
        err instanceof Error ? err.message : "Could not create alert."
      );
    }
  }

  const triggerClasses =
    "inline-flex h-10 shrink-0 items-center gap-1.5 rounded-full border border-border/80 bg-background/50 px-3.5 text-xs font-medium text-foreground transition-colors hover:border-accent/50 hover:text-accent disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background";

  if (!loggedIn) {
    return (
      <Link
        href={`/login?next=${encodeURIComponent(`/stocks/${symbol}`)}`}
        className={triggerClasses}
      >
        <Bell className="h-3.5 w-3.5" aria-hidden="true" />
        <span>Set alert</span>
      </Link>
    );
  }

  const priceUnavailable =
    lastClose === null || !Number.isFinite(lastClose) || lastClose <= 0;

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        onClick={openModal}
        disabled={priceUnavailable}
        title={priceUnavailable ? "Last close unavailable" : `Set alert for ${symbol}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        className={triggerClasses}
      >
        <Bell className="h-3.5 w-3.5" aria-hidden="true" />
        <span>Set alert</span>
      </button>

      {open &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
            onMouseDown={(event) => {
              if (event.target === event.currentTarget) {
                closeModal();
              }
            }}
          >
            <div
              ref={dialogRef}
              role="dialog"
              aria-modal="true"
              aria-labelledby={titleId}
              aria-describedby={descId}
              className="glass-card-border relative w-full max-w-md rounded-2xl bg-card p-6 text-foreground shadow-2xl shadow-black/40"
            >
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2
                    id={titleId}
                    className="font-display text-2xl leading-tight tracking-tight text-foreground"
                  >
                    Set alert for{" "}
                    <span className="font-mono text-xl text-accent">{symbol}</span>
                  </h2>
                  <p id={descId} className="mt-1 font-mono text-xs text-muted tabular-nums">
                    Last close: ₹{lastClose?.toFixed(2)}
                    {bounds
                      ? ` · allowed ₹${bounds.min.toFixed(2)} – ₹${bounds.max.toFixed(2)}`
                      : ""}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={closeModal}
                  aria-label="Close alert dialog"
                  className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-border/70 bg-background/50 text-muted transition-colors hover:border-accent/50 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>

              {showPushNudge && (
                <p className="mt-4 rounded-xl border border-accent/30 bg-accent/10 px-3.5 py-2.5 text-xs text-foreground">
                  Enable notifications in{" "}
                  <Link
                    href="/settings"
                    onClick={closeModal}
                    className="font-semibold text-accent underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  >
                    Settings
                  </Link>{" "}
                  to receive push alerts. Alerts still trigger and appear in your
                  list either way.
                </p>
              )}

              <form onSubmit={handleSubmit} noValidate className="mt-5 space-y-4">
                <fieldset>
                  <legend className="text-xs font-medium text-muted">
                    Condition
                  </legend>
                  <div className="mt-2 grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      aria-pressed={direction === "above"}
                      onClick={() => setDirection("above")}
                      className={`inline-flex h-10 items-center justify-center gap-1.5 rounded-xl border text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                        direction === "above"
                          ? "border-positive/50 bg-positive/15 text-positive"
                          : "border-border/80 bg-background/50 text-muted hover:text-foreground"
                      }`}
                    >
                      <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
                      <span>Above</span>
                    </button>
                    <button
                      type="button"
                      aria-pressed={direction === "below"}
                      onClick={() => setDirection("below")}
                      className={`inline-flex h-10 items-center justify-center gap-1.5 rounded-xl border text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                        direction === "below"
                          ? "border-negative/50 bg-negative/15 text-negative"
                          : "border-border/80 bg-background/50 text-muted hover:text-foreground"
                      }`}
                    >
                      <ArrowDownRight className="h-4 w-4" aria-hidden="true" />
                      <span>Below</span>
                    </button>
                  </div>
                </fieldset>

                <div>
                  <label
                    htmlFor={inputId}
                    className="block text-xs font-medium text-muted"
                  >
                    Target price (₹)
                  </label>
                  <input
                    ref={inputRef}
                    id={inputId}
                    type="number"
                    step="any"
                    inputMode="decimal"
                    value={priceInput}
                    onChange={(event) => {
                      setPriceInput(event.target.value);
                      if (errorText) {
                        setErrorText(null);
                      }
                    }}
                    aria-invalid={errorText !== null}
                    aria-describedby={errorText ? errorId : descId}
                    placeholder={lastClose ? lastClose.toFixed(2) : "0.00"}
                    className="mt-1.5 h-11 w-full rounded-xl border border-border/80 bg-background/70 px-3.5 font-mono text-base tabular-nums text-foreground placeholder:text-muted/60 focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/40"
                  />
                </div>

                {errorText && (
                  <p
                    id={errorId}
                    role="alert"
                    className="rounded-lg border border-negative/35 bg-negative/10 px-3 py-2 text-xs font-medium text-negative"
                  >
                    {errorText}
                  </p>
                )}

                <div className="flex items-center justify-end gap-2.5 pt-2">
                  <button
                    type="button"
                    onClick={closeModal}
                    className="inline-flex h-10 items-center rounded-full border border-border/80 bg-background/50 px-4 text-sm font-medium text-foreground transition-colors hover:border-accent/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={createAlert.isPending}
                    className="inline-flex h-10 items-center rounded-full bg-accent px-5 text-sm font-semibold text-accent-foreground shadow-sm transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
                  >
                    {createAlert.isPending ? "Creating…" : "Create alert"}
                  </button>
                </div>
              </form>
            </div>
          </div>,
          document.body
        )}
    </>
  );
}
