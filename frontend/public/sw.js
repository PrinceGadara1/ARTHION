// Mirrors pure payload parsing and URL validation in src/lib/push/payload.ts.
// Keep both files in sync if defaults or validation rules change.

const DEFAULT_TITLE = "ARTHION alert";
const DEFAULT_TAG = "arthion-alert";
const DEFAULT_URL = "/";

function safeNotificationUrl(url) {
  if (typeof url !== "string" || url.length === 0) {
    return DEFAULT_URL;
  }
  if (!url.startsWith("/") || url.startsWith("//") || url.startsWith("/\\")) {
    return DEFAULT_URL;
  }
  if (/[\u0000-\u001f\u007f]/.test(url)) {
    return DEFAULT_URL;
  }
  return url;
}

function parsePushPayload(raw) {
  let data = raw;
  if (typeof raw === "string") {
    try {
      data = JSON.parse(raw);
    } catch {
      return {
        title: DEFAULT_TITLE,
        body: "",
        tag: DEFAULT_TAG,
        url: DEFAULT_URL,
      };
    }
  }

  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return {
      title: DEFAULT_TITLE,
      body: "",
      tag: DEFAULT_TAG,
      url: DEFAULT_URL,
    };
  }

  const title =
    typeof data.title === "string" && data.title.trim().length > 0
      ? data.title.trim()
      : DEFAULT_TITLE;
  const body = typeof data.body === "string" ? data.body : "";
  const tag =
    typeof data.tag === "string" && data.tag.trim().length > 0
      ? data.tag.trim()
      : DEFAULT_TAG;
  const url = safeNotificationUrl(data.url);

  return { title, body, tag, url };
}

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("push", (event) => {
  let raw = "";
  try {
    raw = event.data ? event.data.text() : "";
  } catch {
    raw = "";
  }

  const payload = parsePushPayload(raw);

  event.waitUntil(
    self.registration.showNotification(payload.title, {
      body: payload.body,
      tag: payload.tag,
      data: { url: payload.url },
    })
  );
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();

  const rawUrl =
    event.notification && event.notification.data
      ? event.notification.data.url
      : undefined;
  const safePath = safeNotificationUrl(rawUrl);

  event.waitUntil(
    (async () => {
      const targetUrl = new URL(safePath, self.location.origin).href;
      const windowClients = await self.clients.matchAll({
        type: "window",
        includeUncontrolled: true,
      });
      const existing = windowClients.find((client) => {
        try {
          return new URL(client.url).origin === self.location.origin;
        } catch {
          return false;
        }
      });

      if (existing) {
        if (typeof existing.navigate === "function") {
          try {
            const navigated = await existing.navigate(targetUrl);
            if (navigated && typeof navigated.focus === "function") {
              return navigated.focus();
            }
          } catch {
            // Fall back to focusing the existing tab if navigation is refused.
          }
        }
        return existing.focus();
      }

      if (typeof self.clients.openWindow === "function") {
        return self.clients.openWindow(targetUrl);
      }
      return undefined;
    })()
  );
});
