"use client";

import { useEffect, useRef, useState } from "react";

import { nextDelay } from "@/lib/ws/backoff";

export type WsStatus =
  | "idle"
  | "connecting"
  | "open"
  | "reconnecting"
  | "auth_failed"
  | "closed";

export type WsFrame = Record<string, unknown>;

export interface UseWebSocketOptions {
  symbols: string[];
  enabled: boolean;
  onMessage: (frame: WsFrame) => void;
  url?: string;
}

export interface WsControllerOptions {
  getSymbols: () => string[];
  onMessage: (frame: WsFrame) => void;
  onStatusChange: (status: WsStatus) => void;
  url: string;
  ticketEndpoint?: string;
  fetchFn?: typeof fetch;
  WebSocketCtor?: typeof WebSocket;
  random?: () => number;
  addEventListenerFn?: (type: string, listener: EventListener) => void;
  removeEventListenerFn?: (type: string, listener: EventListener) => void;
  getVisibilityState?: () => DocumentVisibilityState;
  addVisibilityListenerFn?: (listener: EventListener) => void;
  removeVisibilityListenerFn?: (listener: EventListener) => void;
  onScheduleReconnect?: (delayMs: number, code?: number) => void;
}

export interface WsController {
  start: () => void;
  stop: () => void;
  resubscribe: () => void;
}

const CLOSE_AUTH_REJECTED = 1008;
const CLOSE_SERVER_FULL = 1013;
const SERVER_FULL_MIN_DELAY_MS = 10_000;
const TICKET_ENDPOINT = "/api/auth/ws-ticket";

/**
 * Pure lifecycle controller for ARTHION `/ws/prices` connections.
 * Kept framework-agnostic so Vitest can verify ticket rotation, backoff,
 * ping/pong, close codes, and StrictMode cleanup with fake WebSockets/timers.
 */
export function createWsController(options: WsControllerOptions): WsController {
  const {
    getSymbols,
    onMessage,
    onStatusChange,
    url,
    ticketEndpoint = TICKET_ENDPOINT,
    fetchFn = fetch,
    WebSocketCtor = WebSocket,
    random = Math.random,
    addEventListenerFn = (t, l) => window.addEventListener(t, l),
    removeEventListenerFn = (t, l) => window.removeEventListener(t, l),
    getVisibilityState = () => document.visibilityState,
    addVisibilityListenerFn = (l) => document.addEventListener("visibilitychange", l),
    removeVisibilityListenerFn = (l) => document.removeEventListener("visibilitychange", l),
    onScheduleReconnect,
  } = options;

  let intentionallyClosed = true;
  let connectId = 0;
  let attempt = 0;
  let authRetryUsed = false;
  let status: WsStatus = "idle";
  let socket: WebSocket | null = null;
  let fetchingTicket = false;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let abortController: AbortController | null = null;
  let listenersAttached = false;

  const setStatus = (next: WsStatus) => {
    if (status === next) {
      return;
    }
    status = next;
    onStatusChange(next);
  };

  const clearTimer = () => {
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  };

  const sendSubscribe = (ws: WebSocket) => {
    const symbols = getSymbols();
    if (symbols.length > 0 && ws.readyState === WebSocketCtor.OPEN) {
      ws.send(JSON.stringify({ action: "subscribe", symbols }));
    }
  };

  const scheduleReconnect = (delayMs: number, code?: number) => {
    if (intentionallyClosed) {
      return;
    }
    clearTimer();
    setStatus("reconnecting");
    onScheduleReconnect?.(delayMs, code);
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      void connect();
    }, delayMs);
  };

  const connect = async (): Promise<void> => {
    if (intentionallyClosed || !url) {
      if (!url && !intentionallyClosed) {
        setStatus("closed");
      }
      return;
    }

    clearTimer();
    abortController?.abort();
    const localAbort = new AbortController();
    abortController = localAbort;
    const myId = ++connectId;

    setStatus(attempt > 0 ? "reconnecting" : "connecting");

    let ticket: string;
    fetchingTicket = true;
    try {
      const response = await fetchFn(ticketEndpoint, {
        method: "POST",
        cache: "no-store",
        signal: localAbort.signal,
      });

      if (myId !== connectId || intentionallyClosed) {
        return;
      }

      if (response.status === 401) {
        setStatus("auth_failed");
        return;
      }

      if (!response.ok) {
        scheduleReconnect(nextDelay(attempt++, random));
        return;
      }

      const body = (await response.json()) as { ticket?: unknown };
      if (myId !== connectId || intentionallyClosed) {
        return;
      }
      if (typeof body?.ticket !== "string" || body.ticket.trim().length === 0) {
        scheduleReconnect(nextDelay(attempt++, random));
        return;
      }
      ticket = body.ticket;
    } catch {
      if (myId !== connectId || intentionallyClosed) {
        return;
      }
      scheduleReconnect(nextDelay(attempt++, random));
      return;
    } finally {
      if (myId === connectId) {
        fetchingTicket = false;
      }
    }

    const separator = url.includes("?") ? "&" : "?";
    const ws = new WebSocketCtor(`${url}${separator}ticket=${encodeURIComponent(ticket)}`);
    socket = ws;

    ws.onopen = () => {
      if (myId !== connectId || intentionallyClosed) {
        ws.close();
        return;
      }
      attempt = 0;
      authRetryUsed = false;
      setStatus("open");
      sendSubscribe(ws);
    };

    ws.onmessage = (event: MessageEvent) => {
      if (myId !== connectId || intentionallyClosed) {
        return;
      }
      if (typeof event.data !== "string") {
        return;
      }
      let frame: unknown;
      try {
        frame = JSON.parse(event.data);
      } catch {
        return;
      }
      if (!frame || typeof frame !== "object" || Array.isArray(frame)) {
        return;
      }
      const record = frame as WsFrame;
      if (record.type === "ping") {
        if (ws.readyState === WebSocketCtor.OPEN) {
          ws.send(JSON.stringify({ type: "pong" }));
        }
        return;
      }
      onMessage(record);
    };

    ws.onerror = () => {
      // Browser always emits `close` after `error`; retry logic lives in onclose.
    };

    ws.onclose = (event: CloseEvent) => {
      if (socket === ws) {
        socket = null;
      }
      if (myId !== connectId || intentionallyClosed) {
        return;
      }

      if (event.code === CLOSE_AUTH_REJECTED) {
        if (!authRetryUsed) {
          authRetryUsed = true;
          scheduleReconnect(nextDelay(attempt++, random), event.code);
        } else {
          setStatus("auth_failed");
        }
        return;
      }

      if (event.code === CLOSE_SERVER_FULL) {
        const delay = Math.max(SERVER_FULL_MIN_DELAY_MS, nextDelay(attempt++, random));
        scheduleReconnect(delay, event.code);
        return;
      }

      scheduleReconnect(nextDelay(attempt++, random), event.code);
    };
  };

  const tryImmediateReconnect = () => {
    if (intentionallyClosed || status === "auth_failed" || fetchingTicket) {
      return;
    }
    const isClosed = !socket || socket.readyState === WebSocketCtor.CLOSED;
    if (isClosed) {
      clearTimer();
      void connect();
    }
  };

  const handleOnline: EventListener = () => {
    tryImmediateReconnect();
  };

  const handleVisibility: EventListener = () => {
    if (getVisibilityState() === "visible") {
      tryImmediateReconnect();
    }
  };

  return {
    start() {
      if (!intentionallyClosed) {
        return;
      }
      intentionallyClosed = false;
      attempt = 0;
      authRetryUsed = false;
      if (!listenersAttached) {
        addEventListenerFn("online", handleOnline);
        addVisibilityListenerFn(handleVisibility);
        listenersAttached = true;
      }
      void connect();
    },
    stop() {
      intentionallyClosed = true;
      connectId += 1;
      fetchingTicket = false;
      clearTimer();
      abortController?.abort();
      abortController = null;
      if (listenersAttached) {
        removeEventListenerFn("online", handleOnline);
        removeVisibilityListenerFn(handleVisibility);
        listenersAttached = false;
      }
      if (socket) {
        const closing = socket;
        socket = null;
        closing.onopen = null;
        closing.onmessage = null;
        closing.onerror = null;
        closing.onclose = null;
        closing.close();
      }
      setStatus("closed");
    },
    resubscribe() {
      if (socket && socket.readyState === WebSocketCtor.OPEN) {
        sendSubscribe(socket);
      }
    },
  };
}

function deriveWsUrlFromLocation(): string {
  if (typeof window === "undefined") {
    return "";
  }
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/prices`;
}

/**
 * Custom WebSocket hook for `/ws/prices` using single-use ticket authentication,
 * ping/pong keepalive, exponential jittered backoff, and StrictMode-safe cleanup.
 */
export function useWebSocket({
  symbols,
  enabled,
  onMessage,
  url,
}: UseWebSocketOptions): { status: WsStatus } {
  const [status, setStatus] = useState<WsStatus>(enabled ? "connecting" : "idle");
  const symbolsRef = useRef<string[]>(symbols);
  const onMessageRef = useRef<(frame: WsFrame) => void>(onMessage);
  const controllerRef = useRef<WsController | null>(null);

  useEffect(() => {
    onMessageRef.current = onMessage;
  }, [onMessage]);

  useEffect(() => {
    symbolsRef.current = symbols;
  }, [symbols]);

  const configuredWsUrl = (url ?? process.env.NEXT_PUBLIC_WS_URL ?? "").trim();
  const symbolsKey = symbols.join(",");

  useEffect(() => {
    if (!enabled) {
      return;
    }
    const wsUrl = configuredWsUrl || deriveWsUrlFromLocation();
    const controller = createWsController({
      url: wsUrl,
      getSymbols: () => symbolsRef.current,
      onMessage: (frame) => onMessageRef.current(frame),
      onStatusChange: (next) => setStatus(next),
    });
    controllerRef.current = controller;
    controller.start();

    return () => {
      controllerRef.current = null;
      controller.stop();
    };
  }, [enabled, configuredWsUrl]);

  useEffect(() => {
    if (enabled) {
      controllerRef.current?.resubscribe();
    }
  }, [enabled, symbolsKey]);

  return { status: enabled ? status : "idle" };
}
