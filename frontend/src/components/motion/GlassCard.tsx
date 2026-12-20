import type { HTMLAttributes, ReactNode } from "react";

interface GlassCardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
  /** Optional 2px upward hover lift (transform only, disabled under reduced motion). */
  hoverLift?: boolean;
}

/**
 * Translucent glass surface with backdrop blur, 1px gradient border, and soft shadow.
 * Replaces plain bordered cards. Stays a Server Component.
 */
export function GlassCard({
  children,
  hoverLift = false,
  className = "",
  ...rest
}: GlassCardProps) {
  return (
    <div
      className={`glass-card-border relative rounded-2xl bg-card/70 shadow-lg shadow-black/5 backdrop-blur-md dark:bg-card/60 dark:shadow-black/35 ${
        hoverLift
          ? "transition-transform duration-200 ease-out motion-safe:hover:-translate-y-0.5"
          : ""
      } ${className}`}
      {...rest}
    >
      {children}
    </div>
  );
}
