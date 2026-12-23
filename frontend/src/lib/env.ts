import "server-only";

import { z } from "zod";

const serverEnvSchema = z.object({
  API_BASE_URL: z
    .url({ message: "API_BASE_URL must be a valid URL (e.g. http://localhost:8000/api/v1)" })
    .transform((url) => url.replace(/\/+$/, "")),
});

let cachedEnv: z.infer<typeof serverEnvSchema> | null = null;

function loadServerEnv() {
  if (cachedEnv) {
    return cachedEnv;
  }

  const parsed = serverEnvSchema.safeParse({
    API_BASE_URL: process.env.API_BASE_URL,
  });

  if (!parsed.success) {
    const details = parsed.error.issues
      .map((issue) => `  - ${issue.path.join(".") || "env"}: ${issue.message}`)
      .join("\n");
    throw new Error(
      `Invalid server environment configuration. Copy frontend/.env.local.example to frontend/.env.local and set:\n${details}`
    );
  }

  cachedEnv = parsed.data;
  return cachedEnv;
}

/**
 * Validated lazily on first property access so `next build` does not require
 * runtime-only server variables such as `API_BASE_URL`.
 */
export const env = {
  get API_BASE_URL(): string {
    return loadServerEnv().API_BASE_URL;
  },
};
