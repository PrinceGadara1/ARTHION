"use client";

import { m, useReducedMotion } from "motion/react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

interface NavLinkProps {
  href: string;
  label: string;
  children: ReactNode;
}

const SPRING = { type: "spring", stiffness: 420, damping: 24 } as const;

export function NavLink({ href, label, children }: NavLinkProps) {
  const pathname = usePathname();
  const prefersReduced = useReducedMotion();
  const isActive =
    href === "/"
      ? pathname === "/"
      : pathname === href || pathname.startsWith(`${href}/`);

  const linkClasses = `group relative flex h-10 w-10 items-center justify-center rounded-full transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background ${
    isActive
      ? "bg-accent/15 text-accent shadow-[0_0_20px_-2px_rgb(var(--accent)/0.55)] ring-1 ring-accent/40"
      : "text-muted hover:bg-foreground/5 hover:text-foreground"
  }`;

  const tooltip = (
    <span
      aria-hidden="true"
      className="pointer-events-none absolute left-full ml-3 hidden whitespace-nowrap rounded-full border border-border/80 bg-card/95 px-2.5 py-1 text-xs font-medium text-foreground opacity-0 shadow-lg backdrop-blur-md transition-opacity duration-150 md:block md:group-hover:opacity-100 md:group-focus-visible:opacity-100"
    >
      {label}
    </span>
  );

  if (prefersReduced) {
    return (
      <Link
        href={href}
        aria-label={label}
        aria-current={isActive ? "page" : undefined}
        className={linkClasses}
      >
        {children}
        {tooltip}
      </Link>
    );
  }

  return (
    <m.div whileHover={{ scale: 1.12 }} whileTap={{ scale: 0.96 }} transition={SPRING}>
      <Link
        href={href}
        aria-label={label}
        aria-current={isActive ? "page" : undefined}
        className={linkClasses}
      >
        {children}
        {tooltip}
      </Link>
    </m.div>
  );
}
