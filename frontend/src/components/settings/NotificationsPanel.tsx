"use client";

import { Bell, BellOff, BellRing, Send } from "lucide-react";
import { useEffect, useState } from "react";

import { GlassCard } from "@/components/motion/GlassCard";
import {
  getExistingSubscription,
  getPermissionState,
  isPushSupported,
  subscribeToPush,
  unsubscribeFromPush,
  type PushPermissionState,
} from "@/lib/push/client";
import type { components } from "@/types/api";

type PushTestResponse = components["schemas"]["PushTestResponse"];

type PanelStatus =
  | "loading"
  | "unsupported"
  | "denied"
  | "default"
  | "subscribed";

interface NotificationsPanelProps {
  vapidPublicKey: string | null;
}

function resolveStatus(
  permission: PushPermissionState,
  hasSubscription: boolean
): PanelStatus {
  if (permission === "unsupported") {
    return "unsupported";
  }
  if (permission === "denied") {
    return "denied";
  }
  if (permission === "granted" && hasSubscription) {
    return "subscribed";
  }
  return "default";
}

export function NotificationsPanel({ vapidPublicKey }: NotificationsPanelProps) {
  const [status, setStatus] = useState<PanelStatus>("loading");
  const [permission, setPermission] = useState<PushPermissionState>("default");
  const [busy, setBusy] = useState<"enable" | "disable" | "test" | null>(null);
  const [feedback, setFeedback] = useState<{
    tone: "positive" | "negative" | "neutral";
    text: string;
  } | null>(null);

  useEffect(() => {
    let active = true;

    async function inspectState() {
      if (!isPushSupported()) {
        if (active) {
          setPermission("unsupported");
          setStatus("unsupported");
        }
        return;
      }

      const currentPermission = getPermissionState();
      let hasSub = false;
      if (currentPermission === "granted") {
        try {
          hasSub = (await getExistingSubscription()) !== null;
        } catch {
          hasSub = false;
        }
      }

      if (active) {
        setPermission(currentPermission);
        setStatus(resolveStatus(currentPermission, hasSub));
      }
    }

    void inspectState();

    return () => {
      active = false;
    };
  }, []);

  async function handleEnable() {
    if (busy || !isPushSupported()) {
      return;
    }
    if (!vapidPublicKey) {
      setFeedback({
        tone: "negative",
        text: "Push notifications are currently unavailable because the server VAPID public key is not configured.",
      });
      return;
    }

    setBusy("enable");
    setFeedback(null);

    try {
      // Request notification permission ONLY in response to this user click.
      const nextPermission =
        Notification.permission === "granted"
          ? "granted"
          : await Notification.requestPermission();

      setPermission(nextPermission);

      if (nextPermission !== "granted") {
        setStatus(nextPermission === "denied" ? "denied" : "default");
        setFeedback({
          tone: "neutral",
          text:
            nextPermission === "denied"
              ? "Notifications were blocked. You can re-enable them from your browser's site settings."
              : "Notification permission was dismissed. Click Enable alerts whenever you're ready.",
        });
        return;
      }

      await subscribeToPush(vapidPublicKey);
      setStatus("subscribed");
      setFeedback({
        tone: "positive",
        text: "Browser alerts are enabled for this device.",
      });
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Could not enable push notifications.";
      setFeedback({ tone: "negative", text: message });
    } finally {
      setBusy(null);
    }
  }

  async function handleDisable() {
    if (busy) {
      return;
    }
    setBusy("disable");
    setFeedback(null);

    try {
      await unsubscribeFromPush();
      setStatus("default");
      setFeedback({
        tone: "neutral",
        text: "Alerts have been turned off for this browser.",
      });
    } finally {
      setBusy(null);
    }
  }

  async function handleSendTest() {
    if (busy) {
      return;
    }
    setBusy("test");
    setFeedback(null);

    try {
      const response = await fetch("/api/push/test", { method: "POST" });
      if (!response.ok) {
        let message = "Failed to send test notification.";
        try {
          const body = (await response.json()) as { error?: unknown };
          if (typeof body?.error === "string" && body.error.trim().length > 0) {
            message = body.error;
          }
        } catch {
          // Keep default error message.
        }
        if (response.status === 429) {
          const retryAfter = response.headers.get("retry-after");
          message = retryAfter
            ? `Test limit reached (3/hr). Try again in ${retryAfter}s.`
            : "Test limit reached (3 per hour). Please try again later.";
        }
        setFeedback({ tone: "negative", text: message });
        return;
      }

      const result = (await response.json()) as PushTestResponse;
      if (result.sent > 0) {
        setFeedback({
          tone: "positive",
          text: `Test notification sent (${result.sent} delivered${
            result.failed > 0 ? `, ${result.failed} failed` : ""
          }).`,
        });
      } else {
        setFeedback({
          tone: "negative",
          text:
            result.removed > 0
              ? "Your previous subscription expired and was removed. Turn alerts off and enable them again."
              : "No active push subscriptions received the test notification.",
        });
      }
    } catch {
      setFeedback({
        tone: "negative",
        text: "Network error while sending test notification.",
      });
    } finally {
      setBusy(null);
    }
  }

  return (
    <GlassCard className="p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-border/80 bg-background/60 text-accent">
            {status === "subscribed" ? (
              <BellRing className="h-5 w-5" aria-hidden="true" />
            ) : status === "denied" || status === "unsupported" ? (
              <BellOff className="h-5 w-5 text-muted" aria-hidden="true" />
            ) : (
              <Bell className="h-5 w-5" aria-hidden="true" />
            )}
          </div>
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-foreground">
              Notifications
            </h2>
            <p className="text-sm text-muted">
              Receive price alert push notifications in this browser.
            </p>
          </div>
        </div>

        {status === "subscribed" && (
          <span className="inline-flex items-center rounded-full border border-positive/30 bg-positive/10 px-2.5 py-0.5 text-xs font-medium text-positive">
            Active
          </span>
        )}
        {status === "denied" && (
          <span className="inline-flex items-center rounded-full border border-negative/30 bg-negative/10 px-2.5 py-0.5 text-xs font-medium text-negative">
            Blocked
          </span>
        )}
      </div>

      <div className="mt-5 min-h-[4.5rem] space-y-4">
        {status === "unsupported" && (
          <div className="space-y-2 text-sm text-muted">
            <p className="font-medium text-foreground">
              Push notifications are not supported in this browser.
            </p>
            <p>
              Use a modern desktop browser such as Chrome, Edge, Firefox, Brave,
              or Safari 16.4+ on macOS (or Chrome/Edge/Firefox on Android) to
              receive price alerts.
            </p>
          </div>
        )}

        {status === "denied" && (
          <div className="space-y-2 text-sm text-muted">
            <p className="font-medium text-foreground">
              Notifications are blocked for this site.
            </p>
            <p>
              To re-enable them: click the lock or site-settings icon in your
              browser address bar, set{" "}
              <span className="font-medium text-foreground">Notifications</span>{" "}
              to <span className="font-medium text-foreground">Allow</span>, and
              reload this page.
            </p>
          </div>
        )}

        {(status === "loading" || status === "default") && (
          <div className="space-y-3">
            <p className="text-sm text-muted">
              {status === "default" && permission === "granted"
                ? "Permission is granted, but this browser is not currently subscribed to ARTHION alerts."
                : "Enable browser alerts to get notified when your price alerts trigger, even while this tab is in the background."}
            </p>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleEnable}
                disabled={
                  status === "loading" || busy !== null || !vapidPublicKey
                }
                className="inline-flex items-center gap-2 rounded-full bg-accent px-4 py-2 text-sm font-semibold text-accent-foreground shadow-sm transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                <Bell className="h-4 w-4" aria-hidden="true" />
                <span>
                  {busy === "enable" ? "Enabling…" : "Enable alerts"}
                </span>
              </button>
              {!vapidPublicKey && (
                <span className="text-xs text-muted">
                  Server push key unavailable right now.
                </span>
              )}
            </div>
          </div>
        )}

        {status === "subscribed" && (
          <div className="space-y-3">
            <p className="text-sm text-muted">
              Alerts are active for this browser profile. They will arrive even
              when this tab is in the background, and are automatically turned
              off when you log out.
            </p>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={handleSendTest}
                disabled={busy !== null}
                className="inline-flex items-center gap-2 rounded-full bg-accent px-4 py-2 text-sm font-semibold text-accent-foreground shadow-sm transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                <Send className="h-4 w-4" aria-hidden="true" />
                <span>
                  {busy === "test" ? "Sending…" : "Send test notification"}
                </span>
              </button>
              <button
                type="button"
                onClick={handleDisable}
                disabled={busy !== null}
                className="inline-flex items-center gap-2 rounded-full border border-border/80 bg-background/60 px-4 py-2 text-sm font-medium text-foreground transition-colors hover:border-negative/50 hover:text-negative disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              >
                <BellOff className="h-4 w-4" aria-hidden="true" />
                <span>{busy === "disable" ? "Turning off…" : "Turn off"}</span>
              </button>
            </div>
          </div>
        )}

        {feedback && (
          <p
            role="status"
            aria-live="polite"
            className={`text-sm ${
              feedback.tone === "positive"
                ? "text-positive"
                : feedback.tone === "negative"
                  ? "text-negative"
                  : "text-muted"
            }`}
          >
            {feedback.text}
          </p>
        )}
      </div>

      <p className="mt-5 border-t border-border/60 pt-4 text-xs text-muted">
        Note: iPhone Safari does not deliver push notifications to normal
        websites.
      </p>
    </GlassCard>
  );
}
