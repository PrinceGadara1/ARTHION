import {
  Briefcase,
  LineChart,
  Settings,
  SlidersHorizontal,
  TrendingUp,
} from "lucide-react";

import { NavLink } from "@/components/shell/NavLink";

const NAV_ITEMS = [
  {
    href: "/",
    label: "Markets",
    shortLabel: "Markets",
    icon: TrendingUp,
  },
  {
    href: "/screener",
    label: "Screener",
    shortLabel: "Screener",
    icon: SlidersHorizontal,
  },
  {
    href: "/portfolio",
    label: "Portfolio Tracker",
    shortLabel: "Portfolio",
    icon: Briefcase,
  },
  {
    href: "/nifty",
    label: "NIFTY Prediction",
    shortLabel: "NIFTY",
    icon: LineChart,
  },
  {
    href: "/settings",
    label: "Settings",
    shortLabel: "Settings",
    icon: Settings,
  },
] as const;

export function Sidebar() {
  return (
    <nav
      aria-label="Main"
      className="fixed inset-x-0 bottom-0 z-40 flex h-16 flex-row items-center justify-around border-t border-border bg-card px-1 md:sticky md:top-14 md:h-[calc(100vh-3.5rem)] md:w-60 md:shrink-0 md:flex-col md:items-stretch md:justify-start md:gap-1 md:border-r md:border-t-0 md:px-3 md:py-4"
    >
      {NAV_ITEMS.map(({ href, label, shortLabel, icon: Icon }) => (
        <NavLink key={href} href={href}>
          <Icon className="h-5 w-5 shrink-0 md:h-4 md:w-4" aria-hidden="true" />
          <span className="md:hidden">{shortLabel}</span>
          <span className="hidden truncate md:inline">{label}</span>
        </NavLink>
      ))}
    </nav>
  );
}
