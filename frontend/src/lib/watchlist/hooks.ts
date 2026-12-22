"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { toast } from "@/lib/toast-store";
import {
  WATCHLIST_QUERY_KEY,
  addToCache,
  isInWatchlist,
  normalizeWatchlistSymbol,
  removeFromCache,
  type WatchlistQuoteItem,
  type WatchlistQuotesResponse,
} from "@/lib/watchlist/cache";

async function fetchWatchlist(): Promise<WatchlistQuotesResponse> {
  const response = await fetch("/api/watchlist", {
    cache: "no-store",
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    let message = `Failed to load watchlist (${response.status})`;
    try {
      const body = (await response.json()) as { error?: unknown };
      if (typeof body?.error === "string" && body.error.trim()) {
        message = body.error;
      }
    } catch {
      // Keep default message.
    }
    throw new Error(message);
  }
  return (await response.json()) as WatchlistQuotesResponse;
}

export function useWatchlist(options?: {
  enabled?: boolean;
  initialData?: WatchlistQuotesResponse;
}) {
  return useQuery<WatchlistQuotesResponse>({
    queryKey: WATCHLIST_QUERY_KEY,
    queryFn: fetchWatchlist,
    enabled: options?.enabled ?? true,
    initialData: options?.initialData,
    staleTime: 30_000,
    refetchOnWindowFocus: true,
  });
}

interface ToggleContext {
  previous: WatchlistQuotesResponse | undefined;
  action: "add" | "remove";
}

export function useToggleWatchlist(
  symbol: string,
  seedMeta?: Omit<Partial<WatchlistQuoteItem>, "symbol">
) {
  const queryClient = useQueryClient();
  const cleanSymbol = normalizeWatchlistSymbol(symbol);

  return useMutation<void, Error, "add" | "remove" | undefined, ToggleContext>({
    mutationFn: async (explicitAction) => {
      const current = queryClient.getQueryData<WatchlistQuotesResponse>(
        WATCHLIST_QUERY_KEY
      );
      const action =
        explicitAction ??
        (isInWatchlist(current, cleanSymbol) ? "remove" : "add");

      const method = action === "add" ? "PUT" : "DELETE";
      const response = await fetch(
        `/api/watchlist/${encodeURIComponent(cleanSymbol)}`,
        {
          method,
          headers: { Accept: "application/json" },
        }
      );

      if (!response.ok) {
        let message =
          action === "add"
            ? `Could not add ${cleanSymbol} to watchlist`
            : `Could not remove ${cleanSymbol} from watchlist`;
        try {
          const body = (await response.json()) as { error?: unknown };
          if (typeof body?.error === "string" && body.error.trim()) {
            message = body.error;
          }
        } catch {
          // Keep fallback message.
        }
        throw new Error(message);
      }
    },
    onMutate: async (explicitAction) => {
      await queryClient.cancelQueries({ queryKey: WATCHLIST_QUERY_KEY });
      const previous = queryClient.getQueryData<WatchlistQuotesResponse>(
        WATCHLIST_QUERY_KEY
      );
      const action =
        explicitAction ??
        (isInWatchlist(previous, cleanSymbol) ? "remove" : "add");

      const optimistic =
        action === "add"
          ? addToCache(previous, { ...seedMeta, symbol: cleanSymbol })
          : removeFromCache(previous, cleanSymbol);

      queryClient.setQueryData<WatchlistQuotesResponse>(
        WATCHLIST_QUERY_KEY,
        optimistic
      );
      return { previous, action };
    },
    onError: (err, _vars, context) => {
      if (context) {
        queryClient.setQueryData<WatchlistQuotesResponse | undefined>(
          WATCHLIST_QUERY_KEY,
          context.previous
        );
      }
      toast.error(err.message || `Watchlist update failed for ${cleanSymbol}`);
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: WATCHLIST_QUERY_KEY });
    },
  });
}
