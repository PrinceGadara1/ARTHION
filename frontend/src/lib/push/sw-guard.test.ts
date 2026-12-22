import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

describe("public/sw.js guard", () => {
  const swPath = path.resolve(process.cwd(), "public/sw.js");
  const source = readFileSync(swPath, "utf8");

  it("does not register a fetch listener", () => {
    expect(source).not.toContain('addEventListener("fetch"');
    expect(source).not.toContain("addEventListener('fetch'");
    expect(source).not.toMatch(/addEventListener\s*\(\s*["'`]fetch["'`]/);
    expect(source).not.toMatch(/\bonfetch\b/);
  });

  it("does not access the Cache Storage API", () => {
    expect(source).not.toContain("caches.");
  });
});
