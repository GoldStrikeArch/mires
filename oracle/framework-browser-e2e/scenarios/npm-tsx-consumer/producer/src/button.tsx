import * as React from "react";
import { cn } from "./cn";

export interface ShadcnButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "outline";
}

export function ShadcnButton({
  className,
  variant = "primary",
  children,
  ...props
}: ShadcnButtonProps) {
  const variantClass =
    variant === "outline"
      ? "border-2 border-emerald-600 text-emerald-700"
      : "bg-emerald-600 text-white";
  return (
    <button
      type="button"
      className={cn(
        "inline-flex items-center px-4 py-2 rounded-lg font-semibold",
        variantClass,
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}
