export interface PushPayload {
  title: string;
  body: string;
  tag: string;
  url: string;
}

export const DEFAULT_PUSH_TITLE = "ARTHION alert";
export const DEFAULT_PUSH_TAG = "arthion-alert";
export const DEFAULT_PUSH_URL = "/";

/**
 * Accept only relative same-origin paths starting with "/" (and not "//" or "/\\").
 * Mirrored verbatim in `public/sw.js` — update both together.
 */
export function safeNotificationUrl(url: unknown): string {
  if (typeof url !== "string" || url.length === 0) {
    return DEFAULT_PUSH_URL;
  }
  if (!url.startsWith("/") || url.startsWith("//") || url.startsWith("/\\")) {
    return DEFAULT_PUSH_URL;
  }
  if (/[\u0000-\u001f\u007f]/.test(url)) {
    return DEFAULT_PUSH_URL;
  }
  return url;
}

/**
 * Parse a raw Web Push payload into safe display fields with defaults.
 * Mirrored verbatim in `public/sw.js` — update both together.
 */
export function parsePushPayload(raw: unknown): PushPayload {
  let data: unknown = raw;

  if (typeof raw === "string") {
    try {
      data = JSON.parse(raw);
    } catch {
      return {
        title: DEFAULT_PUSH_TITLE,
        body: "",
        tag: DEFAULT_PUSH_TAG,
        url: DEFAULT_PUSH_URL,
      };
    }
  }

  if (!data || typeof data !== "object" || Array.isArray(data)) {
    return {
      title: DEFAULT_PUSH_TITLE,
      body: "",
      tag: DEFAULT_PUSH_TAG,
      url: DEFAULT_PUSH_URL,
    };
  }

  const record = data as Record<string, unknown>;
  const title =
    typeof record.title === "string" && record.title.trim().length > 0
      ? record.title.trim()
      : DEFAULT_PUSH_TITLE;
  const body = typeof record.body === "string" ? record.body : "";
  const tag =
    typeof record.tag === "string" && record.tag.trim().length > 0
      ? record.tag.trim()
      : DEFAULT_PUSH_TAG;
  const url = safeNotificationUrl(record.url);

  return { title, body, tag, url };
}
