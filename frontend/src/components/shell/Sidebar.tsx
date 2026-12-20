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
    icon: TrendingUp,
  },
  {
    href: "/screener",
    label: "Screener",
    icon: SlidersHorizontal,
  },
  {
    href: "/portfolio",
    label: "Portfolio",
    icon: Briefcase,
  },
  {
    href: "/nifty",
    label: "NIFTY",
    icon: LineChart,
  },
  {
    href: "/settings",
    label: "Settings",
    icon: Settings,
  },
] as const;

export function Sidebar() {
  return (
    <nav
      aria-label="Main"
      className="glass-card-border fixed bottom-4 left-1/2 z-40 flex -translate-x-1/2 flex-row items-center gap-1 rounded-full bg-card/75 p-1.5 shadow-xl shadow-black/20 backdrop-blur-xl dark:bg-card/65 dark:shadow-black/55 md:bottom-auto md:left-4 md:top-1/2 md:-translate-y-1/2 md:translate-x-0 md:flex-col md:gap-1.5 md:p-2"
    >
      {NAV_ITEMS.map(({ href, label, icon: Icon }) => (
        <NavLink key={href} href={href} label={label}>
          <Icon className="h-[18px] w-[18px] shrink-0" aria-hidden="true" />
        </NavLink>
      ))}
    </nav>
  );
}
