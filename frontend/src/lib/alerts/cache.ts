import type { components } from "@/types/api";

export type AlertItem = components["schemas"]["AlertItem"];
export type AlertsListResponse = components["schemas"]["AlertsListResponse"];
export type AlertCreateRequest = components["schemas"]["AlertCreateRequest"];
export type AlertUpdateRequest = components["schemas"]["AlertUpdateRequest"];

export const ALERTS_QUERY_KEY = ["alerts"] as const;

export function countActiveAlerts(items: AlertItem[]): number {
  return items.reduce((acc, item) => acc + (item.status === "active" ? 1 : 0), 0);
}

/**
 * Pure cache helper: prepends `alert` (or replaces an existing row with the same id)
 * and keeps `count` and `active_count` in sync without mutating input.
 */
export function addAlertToCache(
  data: AlertsListResponse | undefined,
  alert: AlertItem
): AlertsListResponse {
  const existing = data?.items ?? [];
  const filtered = existing.filter((item) => item.id !== alert.id);
  const nextItems = [alert, ...filtered];

  return {
    count: nextItems.length,
    active_count: countActiveAlerts(nextItems),
    limit: data?.limit ?? 3,
    items: nextItems,
  };
}

/**
 * Pure cache helper: updates an alert's status immutably.
 * Re-arming (`status === "active"`) clears stale `triggered_at` and `triggered_price`.
 */
export function updateAlertStatusInCache(
  data: AlertsListResponse | undefined,
  id: number,
  status: AlertUpdateRequest["status"]
): AlertsListResponse | undefined {
  if (!data) {
    return undefined;
  }

  let found = false;
  const nextItems = data.items.map((item) => {
    if (item.id !== id) {
      return item;
    }
    found = true;
    if (status === "active") {
      return {
        ...item,
        status,
        triggered_at: null,
        triggered_price: null,
      };
    }
    return { ...item, status };
  });

  if (!found) {
    return data;
  }

  return {
    ...data,
    count: nextItems.length,
    active_count: countActiveAlerts(nextItems),
    items: nextItems,
  };
}

/**
 * Pure cache helper: removes an alert by id immutably and keeps counts in sync.
 */
export function removeAlertFromCache(
  data: AlertsListResponse | undefined,
  id: number
): AlertsListResponse | undefined {
  if (!data) {
    return undefined;
  }

  const nextItems = data.items.filter((item) => item.id !== id);
  if (nextItems.length === data.items.length) {
    return data;
  }

  return {
    ...data,
    count: nextItems.length,
    active_count: countActiveAlerts(nextItems),
    items: nextItems,
  };
}
