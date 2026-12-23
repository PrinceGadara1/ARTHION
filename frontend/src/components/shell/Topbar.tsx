import Link from "next/link";

import { BrandMark } from "@/components/shell/BrandMark";
import { ThemeToggle } from "@/components/shell/ThemeToggle";
import { UserMenu } from "@/components/shell/UserMenu";

export function Topbar() {
  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-2 border-b border-border/60 bg-background/75 px-3 backdrop-blur-xl sm:gap-3 sm:px-6 md:px-8">
      <div className="flex min-w-0 items-center gap-4">
        <Link
          href="/"
          aria-label="ARTHION home"
          className="inline-flex shrink-0 items-center rounded-md py-1 transition-opacity hover:opacity-85 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        >
          <BrandMark size="sm" />
        </Link>
        <span
          aria-hidden="true"
          className="hidden h-4 w-px bg-border/80 lg:block"
        />
        <span className="hidden truncate font-display text-[15px] italic leading-none tracking-wide text-muted lg:block">
          Beyond Data. Into Intelligence.
        </span>
      </div>

      <div className="flex shrink-0 items-center gap-2 sm:gap-3">
        <ThemeToggle />
        <UserMenu />
      </div>
    </header>
  );
}
