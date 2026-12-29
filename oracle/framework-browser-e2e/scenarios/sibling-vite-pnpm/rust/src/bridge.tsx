import * as React from "react";
import { Check } from "lucide-react";

export interface LocalBridgeBadgeProps {
  label: string;
}

/**
 * Out-of-root TSX module inside `rust/src/` (outside `apps/web/`).
 * Importing both `"react"` and `"lucide-react"` here proves `unplugin-mires/vite`
 * re-anchors bare specifiers from out-of-root `.tsx` files to `apps/web/node_modules`
 * under strict pnpm with zero hoisted `react` or `lucide-react`.
 */
export function LocalBridgeBadge({ label }: LocalBridgeBadgeProps) {
  return (
    <span data-testid="local-bridge-badge" className="bridge-badge">
      <Check size={14} data-testid="bridge-lucide-check" />
      <span>{label}</span>
    </span>
  );
}

function composeRefs<T>(...refs: Array<React.Ref<T> | undefined>) {
  return (node: T | null) => {
    for (const ref of refs) {
      if (typeof ref === "function") {
        ref(node);
      } else if (ref && typeof ref === "object" && "current" in ref) {
        (ref as React.MutableRefObject<T | null>).current = node;
      }
    }
  };
}

function mergeSlotProps(
  slotProps: Record<string, any>,
  childProps: Record<string, any>
): Record<string, any> {
  const overrideProps: Record<string, any> = { ...childProps };
  for (const propName of Object.keys(childProps)) {
    const slotVal = slotProps[propName];
    const childVal = childProps[propName];
    if (/^on[A-Z]/.test(propName)) {
      if (typeof slotVal === "function" && typeof childVal === "function") {
        overrideProps[propName] = (...args: any[]) => {
          const res = childVal(...args);
          slotVal(...args);
          return res;
        };
      } else if (typeof slotVal === "function") {
        overrideProps[propName] = slotVal;
      }
    } else if (propName === "style") {
      overrideProps[propName] = { ...(slotVal ?? {}), ...(childVal ?? {}) };
    } else if (propName === "className") {
      overrideProps[propName] = [slotVal, childVal].filter(Boolean).join(" ");
    }
  }
  return { ...slotProps, ...overrideProps };
}

export interface SlotTriggerProps {
  asChild?: boolean;
  className?: string;
  children?: React.ReactNode;
}

/**
 * Radix `Slot`-style trigger proving `asChild` click, `aria-expanded`, `data-state`,
 * `className`, and `ref` propagation onto a Rust `RestProps` component invoked in `rsx!`.
 */
export function SlotTrigger({ asChild, className, children }: SlotTriggerProps) {
  const [open, setOpen] = React.useState(false);
  const slotRef = React.useRef<HTMLElement | null>(null);

  React.useEffect(() => {
    if (slotRef.current) {
      slotRef.current.setAttribute("data-slot-ref-tag", slotRef.current.tagName.toLowerCase());
    }
  });

  const injected: Record<string, any> = {
    "aria-expanded": open,
    "data-state": open ? "open" : "closed",
    className: className ?? "radix-slot-trigger",
    onClick: () => setOpen((prev) => !prev),
  };

  if (!asChild) {
    return (
      <button type="button" ref={slotRef as React.RefObject<HTMLButtonElement>} {...injected}>
        {children}
      </button>
    );
  }

  if (!React.isValidElement(children)) {
    return null;
  }

  const child = children as React.ReactElement<Record<string, any>>;
  const childProps = child.props ?? {};
  const childRef = childProps.ref ?? (child as any).ref;
  const merged = mergeSlotProps(injected, childProps);
  merged.ref = composeRefs(slotRef, childRef);

  return React.cloneElement(child, merged);
}
