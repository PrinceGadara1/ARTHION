export class OriginError extends Error {
  public readonly status = 403;

  constructor(message = "Forbidden: cross-origin request") {
    super(message);
    this.name = "OriginError";
  }
}

export function assertSameOrigin(request: Request): void {
  const origin = request.headers.get("origin");
  if (!origin) {
    return;
  }

  let originHost: string;
  try {
    const parsedOrigin = new URL(origin);
    if (!parsedOrigin.host) {
      throw new Error("missing host");
    }
    originHost = parsedOrigin.host.toLowerCase();
  } catch {
    throw new OriginError("Forbidden: invalid Origin header");
  }

  const forwardedHost = request.headers
    .get("x-forwarded-host")
    ?.split(",")[0]
    ?.trim();
  const hostHeader = request.headers.get("host")?.trim();
  let requestHost = forwardedHost || hostHeader || "";

  if (!requestHost) {
    try {
      requestHost = new URL(request.url).host;
    } catch {
      throw new OriginError("Forbidden: unable to determine request host");
    }
  }

  if (originHost !== requestHost.toLowerCase()) {
    throw new OriginError("Forbidden: cross-origin request");
  }
}
