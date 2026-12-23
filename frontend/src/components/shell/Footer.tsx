import Link from "next/link";

import { BrandMark } from "@/components/shell/BrandMark";

const PLATFORM_LINKS = [
  { href: "/", label: "Markets" },
  { href: "/screener", label: "Screener" },
  { href: "/nifty", label: "NIFTY Forecast" },
  { href: "/watchlist", label: "Watchlist" },
] as const;

const SYSTEM_LINKS = [
  { href: "/settings", label: "Settings" },
  { href: "/status", label: "System Status" },
] as const;

export function Footer() {
  return (
    <footer className="border-t border-border/50 bg-transparent px-4 pb-24 pt-10 sm:px-6 md:pb-10 md:pl-24 md:pr-8">
      <div className="mx-auto max-w-7xl">
        <div className="flex flex-col gap-8 md:flex-row md:items-start md:justify-between">
          <div className="max-w-md space-y-2.5">
            <Link
              href="/"
              aria-label="ARTHION home"
              className="inline-flex rounded-md transition-opacity hover:opacity-85 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
            >
              <BrandMark size="sm" />
            </Link>
            <p className="font-display text-lg italic leading-snug text-accent">
              Beyond Data. Into Intelligence.
            </p>
            <p className="text-xs leading-relaxed text-muted">
              AI-powered equity research, quantitative analytics and predictive
              market intelligence.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-8 sm:gap-12">
            <div className="space-y-2.5">
              <h2 className="font-mono text-[11px] font-medium uppercase tracking-[0.16em] text-muted">
                Platform
              </h2>
              <ul className="space-y-1.5 text-xs">
                {PLATFORM_LINKS.map(({ href, label }) => (
                  <li key={href}>
                    <Link
                      href={href}
                      className="text-foreground/80 transition-colors hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded-sm"
                    >
                      {label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>

            <div className="space-y-2.5">
              <h2 className="font-mono text-[11px] font-medium uppercase tracking-[0.16em] text-muted">
                System
              </h2>
              <ul className="space-y-1.5 text-xs">
                {SYSTEM_LINKS.map(({ href, label }) => (
                  <li key={href}>
                    <Link
                      href={href}
                      className="text-foreground/80 transition-colors hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded-sm"
                    >
                      {label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>

        <div className="mt-8 flex flex-col gap-2 border-t border-border/50 pt-5 text-[11px] text-muted sm:flex-row sm:items-center sm:justify-between">
          <p>© {new Date().getFullYear()} ARTHION. All rights reserved.</p>
          <p>
            Educational project. Not investment advice. Not SEBI registered.
            Data may be delayed or wrong.
          </p>
        </div>
      </div>
    </footer>
  );
}
