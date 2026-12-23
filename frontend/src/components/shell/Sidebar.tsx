import {
  LineChart,
  Settings,
  SlidersHorizontal,
  Star,
  TrendingUp,
} from "lucide-react";

import { NavLink } from "@/components/shell/NavLink";

const PRIMARY_NAV_ITEMS = [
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
    href: "/watchlist",
    label: "Watchlist",
    icon: Star,
  },
  {
    href: "/nifty",
    label: "NIFTY",
    icon: LineChart,
  },
] as const;

export function Sidebar() {
  return (
    <nav
      aria-label="Main"
      className="glass-card-border fixed bottom-4 left-1/2 z-40 flex -translate-x-1/2 flex-row items-center gap-1 rounded-full bg-card/75 p-1.5 shadow-xl shadow-black/20 backdrop-blur-xl dark:bg-card/65 dark:shadow-black/55 md:bottom-auto md:left-4 md:top-1/2 md:-translate-y-1/2 md:translate-x-0 md:flex-col md:gap-1.5 md:p-2"
    >
      {PRIMARY_NAV_ITEMS.map(({ href, label, icon: Icon }) => (
        <NavLink key={href} href={href} label={label}>
          <Icon className="h-[18px] w-[18px] shrink-0" aria-hidden="true" />
        </NavLink>
      ))}
      <span
        aria-hidden="true"
        className="mx-0.5 h-5 w-px bg-border/70 md:mx-0 md:my-0.5 md:h-px md:w-5"
      />
      <NavLink href="/settings" label="Settings">
        <Settings className="h-[18px] w-[18px] shrink-0" aria-hidden="true" />
      </NavLink>
    </nav>
  );
}
