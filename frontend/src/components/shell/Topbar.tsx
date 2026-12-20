import Link from "next/link";

import { ThemeToggle } from "@/components/shell/ThemeToggle";
import { UserMenu } from "@/components/shell/UserMenu";

export function Topbar() {
  return (
    <header className="sticky top-0 z-30 flex h-12 items-center justify-between border-b border-border/60 bg-background/70 px-4 backdrop-blur-md sm:px-6">
      <Link
        href="/"
        aria-label="StockX home"
        className="rounded-sm font-display text-2xl italic leading-none tracking-tight text-foreground transition-opacity hover:opacity-85 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
      >
        Stock<span className="text-accent">X</span>
      </Link>
      <div className="flex items-center gap-2.5 sm:gap-3">
        <ThemeToggle />
        <UserMenu />
      </div>
    </header>
  );
}
