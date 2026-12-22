"use client";

import { create } from "zustand";

export type ToastVariant = "info" | "success" | "error";

export interface ToastItem {
  id: number;
  message: string;
  variant: ToastVariant;
  durationMs: number;
}

interface ToastState {
  toasts: ToastItem[];
  push: (message: string, variant?: ToastVariant, durationMs?: number) => number;
  dismiss: (id: number) => void;
}

let nextToastId = 1;
const MAX_VISIBLE_TOASTS = 4;
const DEFAULT_DURATION_MS = 4000;

export const useToastStore = create<ToastState>((set) => ({
  toasts: [],
  push: (message, variant = "info", durationMs = DEFAULT_DURATION_MS) => {
    const id = nextToastId++;
    set((state) => ({
      toasts: [...state.toasts.slice(-(MAX_VISIBLE_TOASTS - 1)), { id, message, variant, durationMs }],
    }));
    return id;
  },
  dismiss: (id) => {
    set((state) => ({
      toasts: state.toasts.filter((item) => item.id !== id),
    }));
  },
}));

export const toast = {
  info: (message: string, durationMs?: number) =>
    useToastStore.getState().push(message, "info", durationMs),
  success: (message: string, durationMs?: number) =>
    useToastStore.getState().push(message, "success", durationMs),
  error: (message: string, durationMs?: number) =>
    useToastStore.getState().push(message, "error", durationMs),
};
