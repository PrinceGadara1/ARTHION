interface BrandMarkProps {
  /** Render compact icon + wordmark without tagline divider. */
  size?: "sm" | "md" | "lg";
  className?: string;
}

const ICON_SIZES = {
  sm: "h-6 w-6",
  md: "h-7 w-7",
  lg: "h-9 w-9",
} as const;

const WORDMARK_SIZES = {
  sm: "text-[13px] tracking-[0.14em] sm:text-sm sm:tracking-[0.22em]",
  md: "text-[15px] tracking-[0.24em]",
  lg: "text-lg tracking-[0.26em]",
} as const;

/**
 * Geometric ARTHION monogram (architectural apex + ascending intelligence vector)
 * paired with a tracked uppercase wordmark. Pure Server Component.
 */
export function BrandMark({ size = "md", className = "" }: BrandMarkProps) {
  return (
    <span className={`inline-flex items-center gap-2 sm:gap-2.5 ${className}`}>
      <svg
        viewBox="0 0 32 32"
        aria-hidden="true"
        className={`${ICON_SIZES[size]} shrink-0`}
      >
        <rect
          width="32"
          height="32"
          rx="8"
          className="fill-foreground/[0.06] stroke-border/90 dark:fill-card"
          strokeWidth="1.25"
        />
        <path
          d="M8.5 23.5 L16 7.5 L23.5 23.5"
          fill="none"
          className="stroke-foreground"
          strokeWidth="2.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d="M11 19 L16.2 15.2 L22.5 11.8"
          fill="none"
          className="stroke-accent"
          strokeWidth="2.25"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="22.5" cy="11.8" r="2" className="fill-accent" />
      </svg>
      <span
        className={`font-sans font-semibold uppercase leading-none text-foreground ${WORDMARK_SIZES[size]}`}
      >
        ARTHION
      </span>
    </span>
  );
}
