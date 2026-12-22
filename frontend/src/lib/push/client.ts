"use client";

export const PUSH_SYNC_STORAGE_KEY = "sx_push_sync_uid";

export type PushPermissionState = NotificationPermission | "unsupported";

interface SerializedPushSubscription {
  endpoint: string;
  keys: {
    p256dh: string;
    auth: string;
  };
}

export function urlBase64ToUint8Array(
  base64String: string
): Uint8Array<ArrayBuffer> {
  const padding = "=".repeat((4 - (base64String.length % 4)) % 4);
  const base64 = (base64String + padding).replace(/-/g, "+").replace(/_/g, "/");
  const rawData = globalThis.atob(base64);
  const buffer = new ArrayBuffer(rawData.length);
  const outputArray = new Uint8Array(buffer);

  for (let i = 0; i < rawData.length; i += 1) {
    outputArray[i] = rawData.charCodeAt(i);
  }

  return outputArray;
}

export function isPushSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    "serviceWorker" in navigator &&
    "PushManager" in window &&
    "Notification" in window
  );
}

export function getPermissionState(): PushPermissionState {
  if (!isPushSupported()) {
    return "unsupported";
  }
  return Notification.permission;
}

export function clearPushSyncFlag(): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    window.sessionStorage.removeItem(PUSH_SYNC_STORAGE_KEY);
  } catch {
    // Ignore storage access errors (private browsing / restricted contexts).
  }
}

export async function registerWorker(): Promise<ServiceWorkerRegistration> {
  if (!isPushSupported()) {
    throw new Error("Push notifications are not supported in this browser.");
  }
  return navigator.serviceWorker.register("/sw.js", {
    scope: "/",
    updateViaCache: "none",
  });
}

function serializeSubscription(
  subscription: PushSubscription
): SerializedPushSubscription | null {
  const json = subscription.toJSON();
  const endpoint = json.endpoint ?? subscription.endpoint;
  const p256dh = json.keys?.p256dh;
  const auth = json.keys?.auth;

  if (
    typeof endpoint !== "string" ||
    endpoint.length === 0 ||
    typeof p256dh !== "string" ||
    p256dh.length === 0 ||
    typeof auth !== "string" ||
    auth.length === 0
  ) {
    return null;
  }

  return {
    endpoint,
    keys: { p256dh, auth },
  };
}

async function postSubscription(subscription: PushSubscription): Promise<void> {
  const payload = serializeSubscription(subscription);
  if (!payload) {
    throw new Error("Browser returned an incomplete push subscription.");
  }

  const response = await fetch("/api/push/subscribe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    let message = "Failed to save notification subscription.";
    try {
      const body = (await response.json()) as { error?: unknown };
      if (typeof body?.error === "string" && body.error.trim().length > 0) {
        message = body.error;
      }
    } catch {
      // Keep fallback message when error response is non-JSON.
    }
    throw new Error(message);
  }
}

/**
 * Inspect an existing push subscription without registering the service worker.
 */
export async function getExistingSubscription(): Promise<PushSubscription | null> {
  if (!isPushSupported()) {
    return null;
  }
  const registration = await navigator.serviceWorker.getRegistration("/");
  if (!registration) {
    return null;
  }
  return registration.pushManager.getSubscription();
}

export async function subscribeToPush(
  publicKey: string
): Promise<PushSubscription> {
  if (!isPushSupported()) {
    throw new Error("Push notifications are not supported in this browser.");
  }
  if (!publicKey.trim()) {
    throw new Error("Push notifications are not configured on the server.");
  }

  await registerWorker();
  const ready = await navigator.serviceWorker.ready;

  let subscription = await ready.pushManager.getSubscription();
  const createdNew = !subscription;

  if (!subscription) {
    subscription = await ready.pushManager.subscribe({
      userVisibleOnly: true,
      applicationServerKey: urlBase64ToUint8Array(publicKey),
    });
  }

  try {
    await postSubscription(subscription);
  } catch (err) {
    if (createdNew) {
      try {
        await subscription.unsubscribe();
      } catch {
        // Ignore rollback failure and surface the original server error.
      }
    }
    throw err;
  }

  return subscription;
}

export async function unsubscribeFromPush(options?: {
  timeoutMs?: number;
}): Promise<void> {
  if (!isPushSupported()) {
    return;
  }

  const registration = await navigator.serviceWorker.getRegistration("/");
  if (!registration) {
    return;
  }

  const subscription = await registration.pushManager.getSubscription();
  if (!subscription) {
    return;
  }

  const endpoint = subscription.endpoint;

  try {
    await subscription.unsubscribe();
  } catch {
    // Still attempt to drop the server-side record.
  }

  try {
    const signal =
      options?.timeoutMs &&
      typeof AbortSignal !== "undefined" &&
      typeof AbortSignal.timeout === "function"
        ? AbortSignal.timeout(options.timeoutMs)
        : undefined;

    await fetch("/api/push/subscribe", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ endpoint }),
      ...(signal ? { signal } : {}),
    });
  } catch {
    // Tolerate network failures; push services return 404/410 on dead endpoints.
  }
}

/**
 * Re-POST an existing subscription when permission is already "granted" so a
 * rotated endpoint or ownership transfer heals silently. Never registers a
 * service worker when none exists.
 */
export async function syncExistingSubscription(): Promise<boolean> {
  if (!isPushSupported() || getPermissionState() !== "granted") {
    return false;
  }

  try {
    const subscription = await getExistingSubscription();
    if (!subscription) {
      return false;
    }
    await postSubscription(subscription);
    return true;
  } catch {
    return false;
  }
}
