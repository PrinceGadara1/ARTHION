import { describe, expect, it } from "vitest";

import { OriginError, assertSameOrigin } from "@/lib/origin";

describe("assertSameOrigin", () => {
  it("allows requests without an Origin header", () => {
    const req = new Request("http://localhost:3000/api/auth/login", {
      method: "POST",
      headers: { host: "localhost:3000" },
    });
    expect(() => assertSameOrigin(req)).not.toThrow();
  });

  it("allows requests whose Origin host matches the request host", () => {
    const req = new Request("http://localhost:3000/api/auth/login", {
      method: "POST",
      headers: {
        host: "localhost:3000",
        origin: "http://localhost:3000",
      },
    });
    expect(() => assertSameOrigin(req)).not.toThrow();
  });

  it("rejects foreign Origin headers with OriginError (403)", () => {
    const req = new Request("http://localhost:3000/api/auth/login", {
      method: "POST",
      headers: {
        host: "localhost:3000",
        origin: "http://evil.com",
      },
    });
    expect(() => assertSameOrigin(req)).toThrow(OriginError);
    try {
      assertSameOrigin(req);
    } catch (err) {
      expect(err).toMatchObject({ status: 403 });
    }
  });
});
