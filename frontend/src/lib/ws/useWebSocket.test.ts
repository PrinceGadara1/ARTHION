import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  createWsController,
  type WsFrame,
  type WsStatus,
} from "@/lib/ws/useWebSocket";

class FakeWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;
  static instances: FakeWebSocket[] = [];

  readonly url: string;
  readonly sent: string[] = [];
  readyState: number = FakeWebSocket.CONNECTING;
  closeCalls = 0;

  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.closeCalls += 1;
    this.readyState = FakeWebSocket.CLOSED;
  }

  simulateOpen(): void {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.(new Event("open"));
  }

  simulateMessage(data: unknown): void {
    this.onmessage?.({ data: JSON.stringify(data) } as MessageEvent);
  }

  simulateClose(code = 1006): void {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.({ code } as CloseEvent);
  }
}

async function flushMicrotasks(ticks = 5): Promise<void> {
  for (let i = 0; i < ticks; i += 1) {
    await Promise.resolve();
  }
}

function makeHarness(options?: {
  tickets?: Array<{ status: number; ticket?: string }>;
  symbols?: string[];
  random?: () => number;
}) {
  const queue = [...(options?.tickets ?? [])];
  let ticketCounter = 0;
  const fetchCalls: Array<{ input: RequestInfo | URL; init?: RequestInit }> = [];
  const statuses: WsStatus[] = [];
  const messages: WsFrame[] = [];
  const scheduled: Array<{ delayMs: number; code?: number }> = [];
  const windowListeners = new Map<string, Set<EventListener>>();
  const visListeners = new Set<EventListener>();
  let visibility: DocumentVisibilityState = "visible";

  const fetchFn: typeof fetch = async (input, init) => {
    fetchCalls.push({ input, init });
    const next = queue.shift();
    if (next) {
      const payload = next.ticket
        ? { ticket: next.ticket, expires_in: 30 }
        : { error: "nope" };
      return {
        ok: next.status >= 200 && next.status < 300,
        status: next.status,
        json: async () => payload,
      } as Response;
    }
    ticketCounter += 1;
    const ticket = `ticket-${ticketCounter}`;
    return {
      ok: true,
      status: 200,
      json: async () => ({ ticket, expires_in: 30 }),
    } as Response;
  };

  let symbols = options?.symbols ?? ["NIFTY50", "SENSEX"];

  const controller = createWsController({
    url: "ws://localhost:8000/ws/prices",
    getSymbols: () => symbols,
    onMessage: (frame) => messages.push(frame),
    onStatusChange: (status) => statuses.push(status),
    fetchFn,
    WebSocketCtor: FakeWebSocket as unknown as typeof WebSocket,
    random: options?.random ?? (() => 0.5),
    addEventListenerFn: (t, l) => {
      if (!windowListeners.has(t)) {
        windowListeners.set(t, new Set());
      }
      windowListeners.get(t)!.add(l);
    },
    removeEventListenerFn: (t, l) => {
      windowListeners.get(t)?.delete(l);
    },
    getVisibilityState: () => visibility,
    addVisibilityListenerFn: (l) => visListeners.add(l),
    removeVisibilityListenerFn: (l) => visListeners.delete(l),
    onScheduleReconnect: (delayMs, code) => scheduled.push({ delayMs, code }),
  });

  return {
    controller,
    fetchCalls,
    statuses,
    messages,
    scheduled,
    setSymbols(next: string[]) {
      symbols = next;
    },
    emitOnline() {
      windowListeners.get("online")?.forEach((fn) => fn(new Event("online")));
    },
    emitVisibility(state: DocumentVisibilityState) {
      visibility = state;
      visListeners.forEach((fn) => fn(new Event("visibilitychange")));
    },
  };
}

describe("createWsController", () => {
  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("fetches a fresh ticket on every attempt, subscribes on open, and re-subscribes after reconnect", async () => {
    const h = makeHarness();
    h.controller.start();
    await flushMicrotasks();

    expect(h.fetchCalls).toHaveLength(1);
    expect(h.fetchCalls[0].input).toBe("/api/auth/ws-ticket");
    expect(h.fetchCalls[0].init?.method).toBe("POST");
    expect(FakeWebSocket.instances).toHaveLength(1);
    expect(FakeWebSocket.instances[0].url).toBe("ws://localhost:8000/ws/prices?ticket=ticket-1");

    const ws1 = FakeWebSocket.instances[0];
    ws1.simulateOpen();
    expect(h.statuses.at(-1)).toBe("open");
    expect(JSON.parse(ws1.sent[0])).toEqual({
      action: "subscribe",
      symbols: ["NIFTY50", "SENSEX"],
    });

    // Update symbols via ref closure and force close -> reconnect with fresh ticket
    h.setSymbols(["NIFTY50", "TCS"]);
    ws1.simulateClose(1006);
    expect(h.statuses.at(-1)).toBe("reconnecting");
    expect(h.scheduled[0]).toEqual({ delayMs: 1_000, code: 1006 });

    await vi.advanceTimersByTimeAsync(1_000);
    await flushMicrotasks();

    expect(h.fetchCalls).toHaveLength(2);
    expect(FakeWebSocket.instances).toHaveLength(2);
    const ws2 = FakeWebSocket.instances[1];
    expect(ws2.url).toBe("ws://localhost:8000/ws/prices?ticket=ticket-2");

    ws2.simulateOpen();
    expect(JSON.parse(ws2.sent[0])).toEqual({
      action: "subscribe",
      symbols: ["NIFTY50", "TCS"],
    });

    h.controller.stop();
  });

  it("replies pong to ping frames and forwards tick frames", async () => {
    const h = makeHarness();
    h.controller.start();
    await flushMicrotasks();

    const ws = FakeWebSocket.instances[0];
    ws.simulateOpen();
    ws.simulateMessage({ type: "ping" });
    expect(JSON.parse(ws.sent.at(-1)!)).toEqual({ type: "pong" });
    expect(h.messages).toEqual([]);

    const tick = { symbol: "NIFTY50", price: 24510.25, ts: "2026-12-19T09:00:00Z" };
    ws.simulateMessage(tick);
    expect(h.messages).toEqual([tick]);

    h.controller.stop();
  });

  it("does not reconnect after stop (unmount/disable)", async () => {
    const h = makeHarness();
    h.controller.start();
    await flushMicrotasks();

    const ws = FakeWebSocket.instances[0];
    ws.simulateOpen();
    h.controller.stop();
    expect(ws.closeCalls).toBe(1);
    expect(h.statuses.at(-1)).toBe("closed");

    // Even if timers advance or online fires, no new tickets or sockets are created.
    ws.simulateClose(1006);
    h.emitOnline();
    await vi.advanceTimersByTimeAsync(60_000);
    await flushMicrotasks();

    expect(h.fetchCalls).toHaveLength(1);
    expect(FakeWebSocket.instances).toHaveLength(1);
  });

  it("survives StrictMode double-mount with only one live socket", async () => {
    const h = makeHarness();
    h.controller.start(); // mount 1
    h.controller.stop(); // unmount 1 before fetch resolves
    h.controller.start(); // mount 2
    await flushMicrotasks();

    // Even though 2 ticket requests started, only mount 2 opens a socket.
    expect(FakeWebSocket.instances).toHaveLength(1);
    expect(FakeWebSocket.instances[0].url).toContain("ticket-2");
    h.controller.stop();
  });

  it("retries once on close code 1008 with a fresh ticket, then enters auth_failed", async () => {
    const h = makeHarness();
    h.controller.start();
    await flushMicrotasks();

    const ws1 = FakeWebSocket.instances[0];
    ws1.simulateClose(1008);
    expect(h.statuses.at(-1)).toBe("reconnecting");
    expect(h.scheduled).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(h.scheduled[0].delayMs);
    await flushMicrotasks();
    expect(h.fetchCalls).toHaveLength(2);
    expect(FakeWebSocket.instances).toHaveLength(2);

    const ws2 = FakeWebSocket.instances[1];
    ws2.simulateClose(1008);
    expect(h.statuses.at(-1)).toBe("auth_failed");

    await vi.advanceTimersByTimeAsync(60_000);
    await flushMicrotasks();
    expect(h.fetchCalls).toHaveLength(2);
    expect(FakeWebSocket.instances).toHaveLength(2);
  });

  it("stops immediately with auth_failed on ticket HTTP 401", async () => {
    const h = makeHarness({ tickets: [{ status: 401 }] });
    h.controller.start();
    await flushMicrotasks();

    expect(h.statuses.at(-1)).toBe("auth_failed");
    expect(FakeWebSocket.instances).toHaveLength(0);

    await vi.advanceTimersByTimeAsync(60_000);
    await flushMicrotasks();
    expect(h.fetchCalls).toHaveLength(1);
  });

  it("enforces >= 10 s delay on close code 1013 and reconnects immediately on online/visible", async () => {
    const h = makeHarness({ random: () => 0 });
    h.controller.start();
    await flushMicrotasks();

    const ws1 = FakeWebSocket.instances[0];
    ws1.simulateClose(1013);
    expect(h.scheduled[0].delayMs).toBeGreaterThanOrEqual(10_000);

    // Tab becomes visible while closed -> reconnects right away without waiting 10 s.
    h.emitVisibility("visible");
    await flushMicrotasks();
    expect(h.fetchCalls).toHaveLength(2);
    expect(FakeWebSocket.instances).toHaveLength(2);

    h.controller.stop();
  });
});
