"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Loader2, Lock } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { GlassCard } from "@/components/motion/GlassCard";
import { Reveal } from "@/components/motion/Reveal";
import { safeNextPath } from "@/lib/safe-next";

const passwordSchema = z
  .string()
  .min(8, "Password must be at least 8 characters")
  .max(72, "Password must be at most 72 characters")
  .refine(
    (val) => new TextEncoder().encode(val).length <= 72,
    "Password must be at most 72 bytes"
  );

const loginSchema = z.object({
  email: z.string().trim().pipe(z.email("Enter a valid email address")),
  password: passwordSchema,
});

const registerSchema = loginSchema
  .extend({
    confirmPassword: z.string().min(1, "Please confirm your password"),
  })
  .refine((data) => data.password === data.confirmPassword, {
    path: ["confirmPassword"],
    message: "Passwords do not match",
  });

type LoginValues = z.infer<typeof loginSchema>;
type AuthFormValues = LoginValues & { confirmPassword?: string };

interface AuthFormProps {
  mode: "login" | "register";
  nextPath: string;
}

export function AuthForm({ mode, nextPath }: AuthFormProps) {
  const router = useRouter();
  const [serverError, setServerError] = useState<string | null>(null);
  const safeNext = safeNextPath(nextPath);
  const isRegister = mode === "register";

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<AuthFormValues>({
    resolver: zodResolver(isRegister ? registerSchema : loginSchema),
    defaultValues: {
      email: "",
      password: "",
      ...(isRegister ? { confirmPassword: "" } : {}),
    },
  });

  async function onSubmit(values: AuthFormValues) {
    setServerError(null);

    const endpoint = isRegister ? "/api/auth/register" : "/api/auth/login";
    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: values.email,
          password: values.password,
        }),
      });

      if (!response.ok) {
        let message = "Authentication failed. Please try again.";
        try {
          const data = (await response.json()) as { error?: unknown };
          if (typeof data?.error === "string" && data.error.trim().length > 0) {
            message = data.error;
          }
        } catch {
          // Non-JSON error body: keep generic fallback.
        }
        setServerError(message);
        return;
      }

      router.replace(safeNext);
      router.refresh();
    } catch {
      setServerError("Network error. Please try again.");
    }
  }

  const alternateHref = `${isRegister ? "/login" : "/register"}${
    safeNext !== "/" ? `?next=${encodeURIComponent(safeNext)}` : ""
  }`;

  const inputClasses =
    "w-full rounded-xl border border-border bg-background/70 px-3.5 py-2.5 text-sm text-foreground outline-none transition-colors placeholder:text-muted/70 focus:border-accent focus:ring-2 focus:ring-accent/25";

  return (
    <div className="flex min-h-[calc(100vh-8rem)] items-center justify-center px-2 py-8">
      <Reveal className="w-full max-w-md">
        <GlassCard className="p-8">
          <div className="mb-6 flex items-center gap-3.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent/15 text-accent ring-1 ring-accent/30">
              <Lock className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h1 className="font-display text-3xl leading-tight tracking-tight text-foreground">
                {isRegister ? (
                  "Create an account"
                ) : (
                  <>
                    Sign in to <span className="italic">Stock</span>
                    <span className="italic text-accent">X</span>
                  </>
                )}
              </h1>
              <p className="mt-0.5 text-xs text-muted">
                {isRegister
                  ? "Start with a free tier account"
                  : "Access your trading signals and dashboard"}
              </p>
            </div>
          </div>

          <div aria-live="polite" className="min-h-0">
            {serverError ? (
              <div
                role="alert"
                className="mb-4 rounded-xl border border-negative/30 bg-negative/10 px-3.5 py-2.5 text-sm text-negative"
              >
                {serverError}
              </div>
            ) : null}
          </div>

          <form onSubmit={handleSubmit(onSubmit)} noValidate className="space-y-4">
            <div>
              <label
                htmlFor="email"
                className="mb-1.5 block text-sm font-medium text-foreground/90"
              >
                Email
              </label>
              <input
                id="email"
                type="email"
                autoComplete="email"
                aria-invalid={Boolean(errors.email)}
                aria-describedby={errors.email ? "email-error" : undefined}
                className={inputClasses}
                {...register("email")}
              />
              {errors.email && (
                <p id="email-error" className="mt-1 text-xs text-negative">
                  {errors.email.message}
                </p>
              )}
            </div>

            <div>
              <label
                htmlFor="password"
                className="mb-1.5 block text-sm font-medium text-foreground/90"
              >
                Password
              </label>
              <input
                id="password"
                type="password"
                autoComplete={isRegister ? "new-password" : "current-password"}
                aria-invalid={Boolean(errors.password)}
                aria-describedby={errors.password ? "password-error" : undefined}
                className={inputClasses}
                {...register("password")}
              />
              {errors.password && (
                <p id="password-error" className="mt-1 text-xs text-negative">
                  {errors.password.message}
                </p>
              )}
            </div>

            {isRegister && (
              <div>
                <label
                  htmlFor="confirmPassword"
                  className="mb-1.5 block text-sm font-medium text-foreground/90"
                >
                  Confirm password
                </label>
                <input
                  id="confirmPassword"
                  type="password"
                  autoComplete="new-password"
                  aria-invalid={Boolean(errors.confirmPassword)}
                  aria-describedby={
                    errors.confirmPassword ? "confirmPassword-error" : undefined
                  }
                  className={inputClasses}
                  {...register("confirmPassword")}
                />
                {errors.confirmPassword && (
                  <p
                    id="confirmPassword-error"
                    className="mt-1 text-xs text-negative"
                  >
                    {errors.confirmPassword.message}
                  </p>
                )}
              </div>
            )}

            <button
              type="submit"
              disabled={isSubmitting}
              className="flex w-full items-center justify-center gap-2 rounded-full bg-accent px-4 py-2.5 text-sm font-semibold text-accent-foreground shadow-sm transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
            >
              {isSubmitting && (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              )}
              {isRegister ? "Create account" : "Sign in"}
            </button>
          </form>

          <p className="mt-6 text-center text-sm text-muted">
            {isRegister ? "Already have an account?" : "Need an account?"}{" "}
            <Link
              href={alternateHref}
              className="font-medium text-accent underline-offset-4 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded-sm"
            >
              {isRegister ? "Sign in" : "Register"}
            </Link>
          </p>
        </GlassCard>
      </Reveal>
    </div>
  );
}
