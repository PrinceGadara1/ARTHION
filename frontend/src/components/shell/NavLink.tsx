"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

interface NavLinkProps {
  href: string;
  children: ReactNode;
}

export function NavLink({ href, children }: NavLinkProps) {
  const pathname = usePathname();
  const isActive =
    href === "/"
      ? pathname === "/"
      : pathname === href || pathname.startsWith(`${href}/`);

  return (
    <Link
      href={href}
      aria-current={isActive ? "page" : undefined}
      className={`flex flex-col items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium transition md:flex-row md:justify-start md:gap-3 md:px-3 md:py-2 md:text-sm ${
        isActive
          ? "bg-accent/10 text-accent"
          : "text-muted hover:bg-background hover:text-foreground"
      }`}
    >
      {children}
    </Link>
  );
}
