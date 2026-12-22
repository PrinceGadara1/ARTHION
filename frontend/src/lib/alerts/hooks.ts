"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  ALERTS_QUERY_KEY,
  addAlertToCache,
  removeAlertFromCache,
  updateAlertStatusInCache,
  type AlertCreateRequest,
  type AlertItem,
  type AlertUpdateRequest,
  type AlertsListResponse,
} from "@/lib/alerts/cache";
import { mapAlertApiErrorMessage } from "@/lib/alerts/validation";
import { toast } from "@/lib/toast-store";

async function readErrorMessage(
  response: Response,
  fallback: string
): Promise<string> {
  let raw = fallback;
  try {
    const body = (await response.json()) as { error?: unknown };
    if (typeof body?.error === "string" && body.error.trim().length > 0) {
      raw = body.error;
    }
  } catch {
    // Keep fallback error message on non-JSON responses.
  }
  return mapAlertApiErrorMessage(
    response.status,
    raw,
    response.headers.get("retry-after")
  );
}

async function fetchAlerts(): Promise<AlertsListResponse> {
  const response = await fetch("/api/alerts", {
    cache: "no-store",
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(
      await readErrorMessage(response, `Failed to load alerts (${response.status})`)
    );
  }
  return (await response.json()) as AlertsListResponse;
}

export function useAlerts(options?: {
  enabled?: boolean;
  initialData?: AlertsListResponse;
}) {
  return useQuery<AlertsListResponse>({
    queryKey: ALERTS_QUERY_KEY,
    queryFn: fetchAlerts,
    enabled: options?.enabled ?? true,
    initialData: options?.initialData,
    staleTime: 30_000,
    refetchOnWindowFocus: true,
  });
}

export function useCreateAlert() {
  const queryClient = useQueryClient();

  return useMutation<AlertItem, Error, AlertCreateRequest>({
    mutationFn: async (payload) => {
      const response = await fetch("/api/alerts", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        throw new Error(
          await readErrorMessage(response, "Could not create alert")
        );
      }
      return (await response.json()) as AlertItem;
    },
    onSuccess: (created) => {
      queryClient.setQueryData<AlertsListResponse>(ALERTS_QUERY_KEY, (prev) =>
        addAlertToCache(prev, created)
      );
      toast.success(
        `Alert set: ${created.symbol} ${created.direction} ₹${created.target_price.toFixed(2)}`
      );
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ALERTS_QUERY_KEY });
    },
  });
}

interface UpdateAlertVars {
  id: number;
  status: AlertUpdateRequest["status"];
}

interface AlertMutationContext {
  previous: AlertsListResponse | undefined;
}

export function useUpdateAlertStatus() {
  const queryClient = useQueryClient();

  return useMutation<AlertItem, Error, UpdateAlertVars, AlertMutationContext>({
    mutationFn: async ({ id, status }) => {
      const response = await fetch(`/api/alerts/${encodeURIComponent(String(id))}`, {
        method: "PATCH",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status }),
      });
      if (!response.ok) {
        throw new Error(
          await readErrorMessage(response, "Could not update alert")
        );
      }
      return (await response.json()) as AlertItem;
    },
    onMutate: async ({ id, status }) => {
      await queryClient.cancelQueries({ queryKey: ALERTS_QUERY_KEY });
      const previous =
        queryClient.getQueryData<AlertsListResponse>(ALERTS_QUERY_KEY);
      const next = updateAlertStatusInCache(previous, id, status);
      if (next) {
        queryClient.setQueryData<AlertsListResponse>(ALERTS_QUERY_KEY, next);
      }
      return { previous };
    },
    onSuccess: (updated) => {
      queryClient.setQueryData<AlertsListResponse>(ALERTS_QUERY_KEY, (prev) =>
        addAlertToCache(prev, updated)
      );
      toast.success(
        updated.status === "active"
          ? `Alert re-armed for ${updated.symbol}`
          : `Alert cancelled for ${updated.symbol}`
      );
    },
    onError: (err, _vars, context) => {
      if (context) {
        queryClient.setQueryData<AlertsListResponse | undefined>(
          ALERTS_QUERY_KEY,
          context.previous
        );
      }
      toast.error(err.message || "Failed to update alert");
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ALERTS_QUERY_KEY });
    },
  });
}

export function useDeleteAlert() {
  const queryClient = useQueryClient();

  return useMutation<void, Error, number, AlertMutationContext>({
    mutationFn: async (id) => {
      const response = await fetch(`/api/alerts/${encodeURIComponent(String(id))}`, {
        method: "DELETE",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error(
          await readErrorMessage(response, "Could not delete alert")
        );
      }
    },
    onMutate: async (id) => {
      await queryClient.cancelQueries({ queryKey: ALERTS_QUERY_KEY });
      const previous =
        queryClient.getQueryData<AlertsListResponse>(ALERTS_QUERY_KEY);
      const next = removeAlertFromCache(previous, id);
      if (next) {
        queryClient.setQueryData<AlertsListResponse>(ALERTS_QUERY_KEY, next);
      }
      return { previous };
    },
    onSuccess: () => {
      toast.success("Alert deleted");
    },
    onError: (err, _vars, context) => {
      if (context) {
        queryClient.setQueryData<AlertsListResponse | undefined>(
          ALERTS_QUERY_KEY,
          context.previous
        );
      }
      toast.error(err.message || "Failed to delete alert");
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ALERTS_QUERY_KEY });
    },
  });
}
