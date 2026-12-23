# docker/frontend.Dockerfile
#
# Multi-stage production Dockerfile for the ARTHION Next.js 16 frontend
# using `output: "standalone"`.
#
# Build-time vars: NEXT_PUBLIC_WS_URL (leave empty to derive ws/wss from
# window.location behind Caddy), NEXT_PUBLIC_SITE_URL.
# Runtime vars:    API_BASE_URL (e.g. http://api:8000/api/v1).

FROM node:22.23.4-alpine AS deps
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

FROM node:22.23.4-alpine AS builder
WORKDIR /app

ENV NEXT_TELEMETRY_DISABLED=1

# Build-time public variables (baked into client bundles by Next.js).
ARG NEXT_PUBLIC_WS_URL=""
ARG NEXT_PUBLIC_SITE_URL="http://localhost:3000"
ENV NEXT_PUBLIC_WS_URL=${NEXT_PUBLIC_WS_URL} \
    NEXT_PUBLIC_SITE_URL=${NEXT_PUBLIC_SITE_URL:-http://localhost:3000}

COPY --from=deps /app/node_modules ./node_modules

# Explicit COPYs avoid pulling .env.local, .next, or host node_modules into the image.
COPY package.json next.config.mjs postcss.config.mjs tailwind.config.ts tsconfig.json ./
COPY public/ ./public/
COPY src/ ./src/

RUN npm run build

FROM node:22.23.4-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

RUN addgroup --system --gid 1001 nodejs && \
    adduser --system --uid 1001 nextjs

COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs

EXPOSE 3000

CMD ["node", "server.js"]
