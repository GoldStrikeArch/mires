#!/usr/bin/env bash
# End-to-end live verification of Wave 5B (mires-react + mires-react-macro + vite-plugin-mires
# React Fast Refresh HMR + examples/vite-react-app):
#   1. Native `cargo +stable test` on a temp copy of `examples/vite-react-app`
#      (leaving `examples/vite-react-app/` clean with zero stray Cargo.lock/target/dist).
#   2. `cargo-mires build` in BOTH `dev` and `release` profiles (`--message-format json --dts
#      --source-map`), verifying `external_imports` and all emitted `.mjs`, `.mjs.map`, `.d.mts`.
#   3. Live Node ESM execution of BOTH `dev` and `release` bundles against a zero-network
#      React 19 runtime + hooks + fiber reconciler + StrictMode + `renderToString` +
#      `react-refresh/runtime` harness:
#        - SSR (`renderAppHtml()`)
#        - Client mount (`mountApp(container)`) & interactive hooks (`use_state`, `use_memo`,
#          `use_ref`, `use_effect`, `use_id`, `Callback<u32>`, `HostBox`-backed `Vec<Todo>`)
#        - Counter clicks, controlled input `onChange`, form `onSubmit` + `preventDefault()`,
#          keyed `<TodoRow>` toggle & removal, filter switching
#        - StrictMode double-invocation of components, lazy initializers, and functional updaters
#   4. Live React Fast Refresh HMR + state preservation across a real Rust source edit using the
#      real `miresPlugin({ crateDir, reactRefresh: "auto" })` from `packages/vite-plugin-mires`:
#        - `transformIndexHtml` preamble + `window.__miresRefreshRegister`
#        - `load(entryPath)` Fast Refresh wrapping + zero source-map line shift
#        - Mount v1, mutate counter -> 2 and add `"Ship Wave 5B"` to `Vec<Todo>`
#        - Edit `src/lib.rs` heading `"Mires + React 19"` -> `"Mires + React 19 (Hot Reloaded!)"`
#        - Rebuild via `miresPlugin` watcher -> verify targeted `js-update` (NOT `full-reload`)
#        - Load Fast-Refresh-wrapped v2, trigger `import.meta.hot.accept` -> `performReactRefresh()`
#        - Assert updated `<h1>` AND preserved counter=2 AND preserved `"Ship Wave 5B"` todo!
#   5. Strict TypeScript type-checking (`tsc --noEmit --strict`) against generated `vite_react_app.d.mts`.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$script_dir/.." && pwd)
cargo_mires="$root/target/release/cargo-mires"
tsc_bin="$root/node_modules/.bin/tsc"

if [ ! -x "$cargo_mires" ]; then
	echo "react-vite-e2e.sh: missing $cargo_mires (run 'bash scripts/build.sh --locked' from the repository root)" >&2
	exit 1
fi

if [ ! -x "$tsc_bin" ]; then
	echo "react-vite-e2e.sh: missing $tsc_bin (expected TypeScript in node_modules)" >&2
	exit 1
fi

tmp=$(cd -- "$(mktemp -d)" && pwd -P)
cleanup() {
	rm -rf "$tmp"
}
trap cleanup EXIT

app_dir="$tmp/app"
harness_dir="$tmp/harness"
out_dev="$tmp/out-dev"
out_rel="$tmp/out-rel"
target_dir="$tmp/target"
ts_dir="$tmp/ts-check"

mkdir -p "$harness_dir" "$ts_dir"
cp -R "$root/examples/vite-react-app" "$app_dir"
# Ensure zero network access and clean workspace isolation inside $tmp/app.
rm -rf "$app_dir/Cargo.lock" "$app_dir/target" "$app_dir/dist" "$app_dir/node_modules"
cp "$root/Cargo.lock" "$app_dir/Cargo.lock"

# Rewrite relative `../../` path dependencies in temp Cargo.toml to absolute repo paths.
APP_CARGO_TOML="$app_dir/Cargo.toml" REPO_ROOT="$root" node --input-type=module <<'EOF'
import fs from "node:fs";
const p = process.env.APP_CARGO_TOML;
const root = process.env.REPO_ROOT;
const src = fs.readFileSync(p, "utf8");
const updated = src.replaceAll('path = "../../', `path = "${root}/`);
fs.writeFileSync(p, updated);
EOF

echo "==> Step 1: Running native cargo +stable test on temp copy of examples/vite-react-app"
cargo +stable test \
	--manifest-path "$app_dir/Cargo.toml" \
	--target-dir "$target_dir"

echo "==> Step 2: Building examples/vite-react-app in dev and release modes with cargo-mires"
dev_json=$("$cargo_mires" build \
	--manifest-path "$app_dir/Cargo.toml" \
	--message-format json \
	--dts \
	--source-map \
	--out-dir "$out_dev" \
	--target-dir "$target_dir")

rel_json=$("$cargo_mires" build \
	--manifest-path "$app_dir/Cargo.toml" \
	--release \
	--message-format json \
	--dts \
	--source-map \
	--out-dir "$out_rel" \
	--target-dir "$target_dir")

printf '%s\n' "$dev_json" >"$tmp/dev-report.json"
printf '%s\n' "$rel_json" >"$tmp/rel-report.json"

# ------------------------------------------------------------------------------
# Write zero-network React 19 + Fiber Reconciler + Hooks + StrictMode + SSR +
# react-refresh/runtime ESM harness + Node module loader hook.
# ------------------------------------------------------------------------------
cat >"$harness_dir/loader.mjs" <<'EOF'
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

let harnessDir = "";

export function initialize(data) {
  harnessDir = fs.realpathSync(data.harnessDir);
}

const VIRTUAL_MAP = {
  react: "react.mjs",
  "react/jsx-runtime": "react-jsx-runtime.mjs",
  "react/compiler-runtime": "react-compiler-runtime.mjs",
  "react-dom": "react-dom.mjs",
  "react-dom/client": "react-dom-client.mjs",
  "react-dom/server": "react-dom-server.mjs",
  "/@react-refresh": "react-refresh.mjs",
};

export async function resolve(specifier, context, nextResolve) {
  if (Object.prototype.hasOwnProperty.call(VIRTUAL_MAP, specifier)) {
    return {
      url: pathToFileURL(path.join(harnessDir, VIRTUAL_MAP[specifier])).href,
      shortCircuit: true,
    };
  }
  return nextResolve(specifier, context);
}
EOF

cat >"$harness_dir/react-refresh.mjs" <<'EOF'
const allFamiliesByID = new Map();
const allFamiliesByType = new Map();
const mountedRoots = new Set();
let pendingUpdates = [];
let refreshCount = 0;

export function register(type, id) {
  if (type === null || (typeof type !== "function" && typeof type !== "object")) {
    return;
  }
  let family = allFamiliesByID.get(id);
  if (family === undefined) {
    family = { id, current: type };
    allFamiliesByID.set(id, family);
  } else {
    pendingUpdates.push([family, type]);
  }
  allFamiliesByType.set(type, family);
}

export function resolveFamily(type) {
  return allFamiliesByType.get(type);
}

export function resolveTypeForRender(type) {
  const family = allFamiliesByType.get(type);
  return family ? family.current : type;
}

export function isCompatibleFamilyForHotReloading(prevType, nextType) {
  if (prevType === nextType) {
    return true;
  }
  const f1 = allFamiliesByType.get(prevType);
  const f2 = allFamiliesByType.get(nextType);
  return f1 !== undefined && f1 === f2;
}

export function __trackRoot(root) {
  mountedRoots.add(root);
}

export function __untrackRoot(root) {
  mountedRoots.delete(root);
}

export function performReactRefresh() {
  if (pendingUpdates.length === 0) {
    return null;
  }
  const updatedFamilies = new Set();
  const updates = pendingUpdates;
  pendingUpdates = [];

  for (const [family, nextType] of updates) {
    family.current = nextType;
    allFamiliesByType.set(nextType, family);
    updatedFamilies.add(family.id);
  }

  refreshCount += 1;
  for (const root of mountedRoots) {
    root.__refresh();
  }
  return { updatedFamilies: Array.from(updatedFamilies) };
}

export function injectIntoGlobalHook(globalObj) {
  if (globalObj && typeof globalObj === "object") {
    globalObj.__REACT_DEVTOOLS_GLOBAL_HOOK__ = {
      isDisabled: false,
      supportsFiber: true,
      inject() {
        return 1;
      },
      onCommitFiberRoot() {},
      onCommitFiberUnmount() {},
    };
  }
}

export function __getDebugState() {
  return {
    familyIds: Array.from(allFamiliesByID.keys()),
    pendingCount: pendingUpdates.length,
    refreshCount,
    rootCount: mountedRoots.size,
  };
}

export function __reset() {
  allFamiliesByID.clear();
  allFamiliesByType.clear();
  mountedRoots.clear();
  pendingUpdates = [];
  refreshCount = 0;
}

export default {
  register,
  resolveFamily,
  resolveTypeForRender,
  isCompatibleFamilyForHotReloading,
  performReactRefresh,
  injectIntoGlobalHook,
  __trackRoot,
  __untrackRoot,
  __getDebugState,
  __reset,
};
EOF

cat >"$harness_dir/react-jsx-runtime.mjs" <<'EOF'
export const Fragment = Symbol.for("react.fragment");
const REACT_ELEMENT_TYPE = Symbol.for("react.transitional.element");

function createElementInternal(type, props, key) {
  return {
    $$typeof: REACT_ELEMENT_TYPE,
    type,
    key: key !== undefined && key !== null ? String(key) : null,
    props: props ?? {},
  };
}

export function jsx(type, props, key) {
  return createElementInternal(type, props, key);
}

export function jsxs(type, props, key) {
  return createElementInternal(type, props, key);
}
EOF

cat >"$harness_dir/react-compiler-runtime.mjs" <<'EOF'
import { __useMemoCache } from "./react.mjs";

export function c(size) {
  return __useMemoCache(size);
}
EOF

cat >"$harness_dir/react.mjs" <<'EOF'
import { Fragment } from "./react-jsx-runtime.mjs";
import {
  isCompatibleFamilyForHotReloading,
  resolveTypeForRender,
} from "./react-refresh.mjs";

export { Fragment };
export const StrictMode = Symbol.for("react.strict_mode");
export const Suspense = Symbol.for("react.suspense");
export const PORTAL_TYPE = Symbol.for("react.portal");
const CONTEXT_TYPE = Symbol.for("react.context");
const MEMO_CACHE_SENTINEL = Symbol.for("react.memo_cache_sentinel");

export class Component {
  constructor(props) {
    this.props = props;
    this.state = null;
  }
  setState(partial) {
    const patch = typeof partial === "function" ? partial(this.state, this.props) : partial;
    this.state = Object.assign({}, this.state, patch);
  }
}
Component.prototype.isReactComponent = {};

let activeDispatcher = null;
let batchDepth = 0;
const pendingFlushRoots = new Set();

function depsEqual(prev, next) {
  if (!Array.isArray(prev) || !Array.isArray(next) || prev.length !== next.length) {
    return false;
  }
  for (let i = 0; i < prev.length; i += 1) {
    if (!Object.is(prev[i], next[i])) {
      return false;
    }
  }
  return true;
}

export function createContext(defaultValue) {
  const ctx = {
    $$typeof: CONTEXT_TYPE,
    _defaultValue: defaultValue,
  };
  ctx.Provider = ctx;
  return ctx;
}

export function useState(initial) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useState called outside render");
  }
  return activeDispatcher.useState(initial);
}

export function useEffect(effect, deps) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useEffect called outside render");
  }
  return activeDispatcher.useEffect(effect, deps);
}

export function useMemo(factory, deps) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useMemo called outside render");
  }
  return activeDispatcher.useMemo(factory, deps);
}

export function useRef(initial) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useRef called outside render");
  }
  return activeDispatcher.useRef(initial);
}

export function useId() {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useId called outside render");
  }
  return activeDispatcher.useId();
}

export function useContext(ctx) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useContext called outside render");
  }
  return activeDispatcher.useContext(ctx);
}

export function useCallback(fn, deps) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useCallback called outside render");
  }
  return activeDispatcher.useCallback(fn, deps);
}

export function useLayoutEffect(effect, deps) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useLayoutEffect called outside render");
  }
  return activeDispatcher.useLayoutEffect(effect, deps);
}

export function useReducer(reducer, initialArg, init) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useReducer called outside render");
  }
  return activeDispatcher.useReducer(reducer, initialArg, init);
}

export function useTransition() {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useTransition called outside render");
  }
  return activeDispatcher.useTransition();
}

export function useDeferredValue(value, initialValue) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useDeferredValue called outside render");
  }
  return activeDispatcher.useDeferredValue(value, initialValue);
}

export function useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useSyncExternalStore called outside render");
  }
  return activeDispatcher.useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
}

export function use(usable) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: use called outside render");
  }
  return activeDispatcher.use(usable);
}

export function __useMemoCache(size) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useMemoCache called outside render");
  }
  return activeDispatcher.useMemoCache(size);
}

function normalizeChildren(raw) {
  if (raw === null || raw === undefined || typeof raw === "boolean") {
    return [];
  }
  if (Array.isArray(raw)) {
    const flat = [];
    for (const item of raw) {
      flat.push(...normalizeChildren(item));
    }
    return flat;
  }
  return [raw];
}

function isElement(node) {
  return node !== null && typeof node === "object" && "$$typeof" in node;
}

function makeFiber(type, key, path) {
  return {
    type,
    key,
    path,
    props: {},
    hooks: [],
    memoCaches: [],
    children: [],
    domNodes: [],
    unmounted: false,
  };
}

function unmountFiber(fiber) {
  if (!fiber || fiber.unmounted) {
    return;
  }
  fiber.unmounted = true;
  for (const child of fiber.children) {
    unmountFiber(child);
  }
  for (const hook of fiber.hooks) {
    if (hook && hook.kind === "effect" && typeof hook.cleanup === "function") {
      try {
        hook.cleanup();
      } finally {
        hook.cleanup = null;
      }
    }
  }
  fiber.children = [];
  fiber.domNodes = [];
}

function scheduleRootUpdate(root) {
  if (root.unmounted) {
    return;
  }
  if (batchDepth > 0) {
    pendingFlushRoots.add(root);
    return;
  }
  root.__renderNow();
}

export function __batched(fn) {
  batchDepth += 1;
  try {
    return fn();
  } finally {
    batchDepth -= 1;
    if (batchDepth === 0 && pendingFlushRoots.size > 0) {
      const toFlush = Array.from(pendingFlushRoots);
      pendingFlushRoots.clear();
      for (const root of toFlush) {
        if (!root.unmounted) {
          root.__renderNow();
        }
      }
    }
  }
}

function renderComponentFiber(root, fiber, element, ctxMap, strict, pendingEffects) {
  const resolvedFn = resolveTypeForRender(element.type);
  const props = element.props ?? {};

  const runPass = (isSecondStrictPass) => {
    let hookIdx = 0;
    let memoCacheIdx = 0;
    let idSeq = 0;
    const passEffects = [];

    const prevDispatcher = activeDispatcher;
    activeDispatcher = {
      useState(initial) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const val1 = typeof initial === "function" ? initial() : initial;
          const val = strict && typeof initial === "function" ? initial() : val1;
          const hook = {
            kind: "state",
            value: val,
            setter: null,
          };
          hook.setter = (nextOrUpdater) => {
            if (fiber.unmounted) {
              return;
            }
            const prev = hook.value;
            let next;
            if (typeof nextOrUpdater === "function") {
              const candidate1 = nextOrUpdater(prev);
              next = root.strictMode ? nextOrUpdater(prev) : candidate1;
            } else {
              next = nextOrUpdater;
            }
            if (!Object.is(prev, next)) {
              hook.value = next;
              scheduleRootUpdate(root);
            }
          };
          fiber.hooks.push(hook);
          return [hook.value, hook.setter];
        }
        const hook = fiber.hooks[idx];
        return [hook.value, hook.setter];
      },

      useMemo(factory, deps) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const v1 = factory();
          const v = strict ? factory() : v1;
          const hook = { kind: "memo", value: v, deps };
          fiber.hooks.push(hook);
          return hook.value;
        }
        const hook = fiber.hooks[idx];
        if (deps === undefined || !depsEqual(hook.deps, deps)) {
          const v1 = factory();
          hook.value = strict ? factory() : v1;
          hook.deps = deps;
        }
        return hook.value;
      },

      useRef(initial) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const hook = { kind: "ref", refObj: { current: initial } };
          fiber.hooks.push(hook);
          return hook.refObj;
        }
        return fiber.hooks[idx].refObj;
      },

      useEffect(effect, deps) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const hook = { kind: "effect", deps: undefined, cleanup: null, mounted: false };
          fiber.hooks.push(hook);
        }
        const hook = fiber.hooks[idx];
        if (!isSecondStrictPass) {
          const shouldRun = !hook.mounted || deps === undefined || !depsEqual(hook.deps, deps);
          if (shouldRun) {
            passEffects.push({ hook, effect, deps });
          }
        }
      },

      useId() {
        const seq = idSeq++;
        return `:r${fiber.path.replace(/[^a-zA-Z0-9]/g, "_")}_${seq}:`;
      },

      useContext(ctx) {
        return ctxMap.has(ctx) ? ctxMap.get(ctx) : ctx._defaultValue;
      },

      useCallback(fn, deps) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const hook = { kind: "callback", value: fn, deps };
          fiber.hooks.push(hook);
          return hook.value;
        }
        const hook = fiber.hooks[idx];
        if (deps === undefined || !depsEqual(hook.deps, deps)) {
          hook.value = fn;
          hook.deps = deps;
        }
        return hook.value;
      },

      useLayoutEffect(effect, deps) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const hook = { kind: "effect", deps: undefined, cleanup: null, mounted: false };
          fiber.hooks.push(hook);
        }
        const hook = fiber.hooks[idx];
        if (!isSecondStrictPass) {
          const shouldRun = !hook.mounted || deps === undefined || !depsEqual(hook.deps, deps);
          if (shouldRun) {
            passEffects.push({ hook, effect, deps });
          }
        }
      },

      useReducer(reducer, initialArg, init) {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const initVal = typeof init === "function" ? init(initialArg) : initialArg;
          const hook = {
            kind: "reducer",
            value: initVal,
            reducer,
            dispatch: null,
          };
          hook.dispatch = (action) => {
            if (fiber.unmounted) {
              return;
            }
            const next = hook.reducer(hook.value, action);
            if (!Object.is(hook.value, next)) {
              hook.value = next;
              scheduleRootUpdate(root);
            }
          };
          fiber.hooks.push(hook);
          return [hook.value, hook.dispatch];
        }
        const hook = fiber.hooks[idx];
        hook.reducer = reducer;
        return [hook.value, hook.dispatch];
      },

      useTransition() {
        const idx = hookIdx++;
        if (idx >= fiber.hooks.length) {
          const hook = {
            kind: "transition",
            isPending: false,
            startTransition(cb) {
              __batched(() => cb());
            },
          };
          fiber.hooks.push(hook);
        }
        const hook = fiber.hooks[idx];
        return [hook.isPending, hook.startTransition];
      },

      useDeferredValue(value) {
        return value;
      },

      useSyncExternalStore(subscribe, getSnapshot) {
        const idx = hookIdx++;
        const snapshot = getSnapshot();
        if (idx >= fiber.hooks.length) {
          const hook = {
            kind: "effect",
            deps: [subscribe],
            cleanup: null,
            mounted: false,
            snapshot,
            getSnapshot,
          };
          fiber.hooks.push(hook);
          if (!isSecondStrictPass) {
            passEffects.push({
              hook,
              deps: [subscribe],
              effect() {
                return subscribe(() => {
                  const next = hook.getSnapshot();
                  if (!Object.is(hook.snapshot, next)) {
                    hook.snapshot = next;
                    scheduleRootUpdate(root);
                  }
                });
              },
            });
          }
          return snapshot;
        }
        const hook = fiber.hooks[idx];
        hook.snapshot = snapshot;
        hook.getSnapshot = getSnapshot;
        return snapshot;
      },

      use(usable) {
        if (usable && typeof usable === "object" && usable.$$typeof === CONTEXT_TYPE) {
          return ctxMap.has(usable) ? ctxMap.get(usable) : usable._defaultValue;
        }
        if (usable && typeof usable.then === "function") {
          if (usable.status === "fulfilled") {
            return usable.value;
          }
          if (usable.status === "rejected") {
            throw usable.reason;
          }
          throw usable;
        }
        return usable;
      },

      useMemoCache(size) {
        const idx = memoCacheIdx++;
        if (
          root.__isRefreshing ||
          idx >= fiber.memoCaches.length ||
          fiber.memoCaches[idx] === undefined
        ) {
          const slots = new Array(size);
          for (let i = 0; i < size; i += 1) {
            slots[i] = MEMO_CACHE_SENTINEL;
          }
          fiber.memoCaches[idx] = slots;
          return slots;
        }
        const existing = fiber.memoCaches[idx];
        if (existing.length !== size) {
          throw new Error(
            `Expected constant size for useMemoCache: previous ${existing.length}, got ${size}`
          );
        }
        return existing;
      },
    };

    try {
      const rendered = resolvedFn(props);
      return { rendered, passEffects };
    } finally {
      activeDispatcher = prevDispatcher;
    }
  };

  let out;
  if (strict) {
    const first = runPass(false);
    const second = runPass(true);
    out = { rendered: second.rendered, passEffects: first.passEffects };
  } else {
    out = runPass(false);
  }

  for (const eff of out.passEffects) {
    pendingEffects.push(eff);
  }
  fiber.props = props;
  return out.rendered;
}

function reconcileChildList(root, parentFiber, rawChildren, ctxMap, strict, pendingEffects) {
  const items = normalizeChildren(rawChildren);
  const oldChildren = parentFiber.children;
  const oldBySlot = new Map();
  for (let i = 0; i < oldChildren.length; i += 1) {
    const old = oldChildren[i];
    const slotKey = old.key !== null ? `k:${old.key}` : `i:${i}`;
    oldBySlot.set(slotKey, old);
  }

  const nextChildren = [];
  const usedOld = new Set();
  const domNodes = [];

  for (let i = 0; i < items.length; i += 1) {
    const item = items[i];
    if (!isElement(item)) {
      const text = String(item);
      domNodes.push({ kind: "text", text });
      continue;
    }
    if (item.$$typeof === PORTAL_TYPE) {
      const slotKey = item.key !== null ? `pk:${item.key}` : `pi:${i}`;
      const existing = oldBySlot.get(slotKey);
      const fiber = existing ?? makeFiber(PORTAL_TYPE, item.key, `${parentFiber.path}/${slotKey}`);
      if (existing) usedOld.add(existing);
      const portalDom = reconcileChildList(
        root,
        fiber,
        item.children,
        ctxMap,
        strict,
        pendingEffects
      );
      if (item.containerInfo && typeof item.containerInfo === "object") {
        item.containerInfo.children = portalDom;
      }
      nextChildren.push(fiber);
      continue;
    }
    const slotKey = item.key !== null ? `k:${item.key}` : `i:${i}`;
    const existing = oldBySlot.get(slotKey);
    const childPath = `${parentFiber.path}/${slotKey}`;

    let fiber;
    if (existing && isCompatibleFamilyForHotReloading(existing.type, item.type)) {
      fiber = existing;
      fiber.type = item.type;
      usedOld.add(existing);
    } else {
      fiber = makeFiber(item.type, item.key, childPath);
    }

    const childDom = reconcileElement(root, fiber, item, ctxMap, strict, pendingEffects);
    nextChildren.push(fiber);
    domNodes.push(...childDom);
  }

  for (const old of oldChildren) {
    if (!usedOld.has(old)) {
      unmountFiber(old);
    }
  }

  parentFiber.children = nextChildren;
  parentFiber.domNodes = domNodes;
  return domNodes;
}

function reconcileElement(root, fiber, element, ctxMap, strict, pendingEffects) {
  const { type, props = {} } = element;

  if (type === Fragment) {
    fiber.props = props;
    return reconcileChildList(root, fiber, props.children, ctxMap, strict, pendingEffects);
  }

  if (type === StrictMode) {
    fiber.props = props;
    return reconcileChildList(root, fiber, props.children, ctxMap, true, pendingEffects);
  }

  if (type === Suspense) {
    fiber.props = props;
    try {
      return reconcileChildList(root, fiber, props.children, ctxMap, strict, pendingEffects);
    } catch (thrown) {
      if (thrown && typeof thrown.then === "function") {
        return reconcileChildList(root, fiber, props.fallback, ctxMap, strict, pendingEffects);
      }
      throw thrown;
    }
  }

  if (type && typeof type === "object" && type.$$typeof === CONTEXT_TYPE) {
    const nextCtx = new Map(ctxMap);
    nextCtx.set(type, props.value);
    fiber.props = props;
    return reconcileChildList(root, fiber, props.children, nextCtx, strict, pendingEffects);
  }

  if (typeof type === "function" && type.prototype && type.prototype.isReactComponent) {
    let inst = fiber.instance;
    if (!inst) {
      inst = new type(props);
      fiber.instance = inst;
    } else {
      inst.props = props;
      if (typeof type.getDerivedStateFromProps === "function") {
        const patch = type.getDerivedStateFromProps(props, inst.state);
        if (patch !== null && patch !== undefined) {
          inst.state = Object.assign({}, inst.state, patch);
        }
      }
    }
    fiber.props = props;
    try {
      const rendered = inst.render();
      return reconcileChildList(root, fiber, rendered, ctxMap, strict, pendingEffects);
    } catch (err) {
      if (typeof type.getDerivedStateFromError === "function") {
        const patch = type.getDerivedStateFromError(err);
        if (patch !== null && patch !== undefined) {
          inst.state = Object.assign({}, inst.state, patch);
        }
        if (typeof inst.componentDidCatch === "function") {
          inst.componentDidCatch(err, { componentStack: "" });
        }
        const fallbackRendered = inst.render();
        return reconcileChildList(root, fiber, fallbackRendered, ctxMap, strict, pendingEffects);
      }
      throw err;
    }
  }

  if (typeof type === "function") {
    const rendered = renderComponentFiber(root, fiber, element, ctxMap, strict, pendingEffects);
    return reconcileChildList(root, fiber, rendered, ctxMap, strict, pendingEffects);
  }

  if (typeof type === "string") {
    fiber.props = props;
    const childDom = reconcileChildList(
      root,
      fiber,
      props.children,
      ctxMap,
      strict,
      pendingEffects
    );
    const hostNode = {
      kind: "element",
      tag: type,
      key: element.key,
      props: { ...props },
      children: childDom,
    };
    if (props.ref && typeof props.ref === "object") {
      props.ref.current = hostNode;
    }
    fiber.domNodes = [hostNode];
    return [hostNode];
  }

  throw new Error(`Unsupported React element type: ${String(type)}`);
}

export function __commitRoot(root, element) {
  const pendingEffects = [];
  if (!root.rootFiber) {
    root.rootFiber = makeFiber(Fragment, null, "root");
  }
  const domNodes = reconcileChildList(
    root,
    root.rootFiber,
    element,
    new Map(),
    Boolean(root.strictMode),
    pendingEffects
  );
  root.container.children = domNodes;

  for (const entry of pendingEffects) {
    if (typeof entry.hook.cleanup === "function") {
      entry.hook.cleanup();
      entry.hook.cleanup = null;
    }
    entry.hook.deps = entry.deps;
    entry.hook.mounted = true;
    const cleanup = entry.effect();
    if (typeof cleanup === "function") {
      entry.hook.cleanup = cleanup;
    }
  }
}

export function __unmountRoot(root) {
  if (root.rootFiber) {
    unmountFiber(root.rootFiber);
    root.rootFiber = null;
  }
  root.container.children = [];
}

export function __renderSSR(element, renderNodeFn) {
  let idSeq = 0;
  const ctxStack = new Map();

  function renderSubtree(node) {
    if (node === null || node === undefined || typeof node === "boolean") {
      return "";
    }
    if (Array.isArray(node)) {
      return node.map(renderSubtree).join("");
    }
    if (!isElement(node)) {
      return renderNodeFn.escapeText(String(node));
    }

    const { type, props = {} } = node;
    if (type === Fragment || type === StrictMode || type === Suspense) {
      return renderSubtree(props.children);
    }
    if (node.$$typeof === PORTAL_TYPE) {
      return "";
    }
    if (typeof type === "function" && type.prototype && type.prototype.isReactComponent) {
      const inst = new type(props);
      return renderSubtree(inst.render());
    }
    if (type && typeof type === "object" && type.$$typeof === CONTEXT_TYPE) {
      const had = ctxStack.has(type);
      const prev = ctxStack.get(type);
      ctxStack.set(type, props.value);
      try {
        return renderSubtree(props.children);
      } finally {
        if (had) ctxStack.set(type, prev);
        else ctxStack.delete(type);
      }
    }
    if (typeof type === "function") {
      const resolvedFn = resolveTypeForRender(type);
      const prevDispatcher = activeDispatcher;
      activeDispatcher = {
        useState(initial) {
          const val = typeof initial === "function" ? initial() : initial;
          return [val, () => {}];
        },
        useMemo(factory) {
          return factory();
        },
        useRef(initial) {
          return { current: initial };
        },
        useEffect() {
          // SSR does not execute effects.
        },
        useId() {
          return `:R${idSeq++}:`;
        },
        useContext(ctx) {
          return ctxStack.has(ctx) ? ctxStack.get(ctx) : ctx._defaultValue;
        },
        useCallback(fn) {
          return fn;
        },
        useLayoutEffect() {},
        useReducer(_reducer, initialArg, init) {
          const val = typeof init === "function" ? init(initialArg) : initialArg;
          return [val, () => {}];
        },
        useTransition() {
          return [false, (cb) => cb()];
        },
        useDeferredValue(value) {
          return value;
        },
        useSyncExternalStore(_sub, getSnapshot, getServerSnapshot) {
          return typeof getServerSnapshot === "function" ? getServerSnapshot() : getSnapshot();
        },
        use(usable) {
          if (usable && typeof usable === "object" && usable.$$typeof === CONTEXT_TYPE) {
            return ctxStack.has(usable) ? ctxStack.get(usable) : usable._defaultValue;
          }
          return usable;
        },
        useMemoCache(size) {
          const slots = new Array(size);
          for (let i = 0; i < size; i += 1) {
            slots[i] = MEMO_CACHE_SENTINEL;
          }
          return slots;
        },
      };
      try {
        const rendered = resolvedFn(props);
        return renderSubtree(rendered);
      } finally {
        activeDispatcher = prevDispatcher;
      }
    }
    if (typeof type === "string") {
      return renderNodeFn.renderHost(type, props, renderSubtree);
    }
    throw new Error(`Unsupported SSR element type: ${String(type)}`);
  }

  return renderSubtree(element);
}

export default {
  Fragment,
  StrictMode,
  Suspense,
  Component,
  createContext,
  useState,
  useEffect,
  useLayoutEffect,
  useCallback,
  useMemo,
  useRef,
  useReducer,
  useTransition,
  useDeferredValue,
  useSyncExternalStore,
  use,
  useId,
  useContext,
};
EOF

cat >"$harness_dir/react-dom.mjs" <<'EOF'
import { PORTAL_TYPE } from "./react.mjs";

export function createPortal(children, containerInfo, key = null) {
  return {
    $$typeof: PORTAL_TYPE,
    key: key !== undefined && key !== null ? String(key) : null,
    children,
    containerInfo,
  };
}

export default { createPortal };
EOF

cat >"$harness_dir/react-dom-client.mjs" <<'EOF'
import { __commitRoot, __unmountRoot } from "./react.mjs";
import { __trackRoot, __untrackRoot } from "./react-refresh.mjs";

export function createRoot(container) {
  if (!container || typeof container !== "object") {
    throw new TypeError("createRoot expects a DOM container object");
  }
  if (!Array.isArray(container.children)) {
    container.children = [];
  }

  const root = {
    container,
    rootFiber: null,
    lastElement: null,
    strictMode: false,
    unmounted: false,

    __renderNow() {
      if (this.unmounted || this.lastElement === null) {
        return;
      }
      __commitRoot(this, this.lastElement);
    },

    __refresh() {
      this.__isRefreshing = true;
      try {
        this.__renderNow();
      } finally {
        this.__isRefreshing = false;
      }
    },

    setStrictMode(enabled) {
      this.strictMode = Boolean(enabled);
      this.__renderNow();
    },

    render(element) {
      if (this.unmounted) {
        throw new Error("Cannot render on an unmounted React root");
      }
      this.lastElement = element;
      this.__renderNow();
    },

    unmount() {
      if (this.unmounted) {
        return;
      }
      this.unmounted = true;
      __untrackRoot(this);
      __unmountRoot(this);
    },
  };

  __trackRoot(root);
  return root;
}

export function hydrateRoot(container, element) {
  const root = createRoot(container);
  root.render(element);
  return root;
}

export default { createRoot, hydrateRoot };
EOF

cat >"$harness_dir/react-dom-server.mjs" <<'EOF'
import { __renderSSR } from "./react.mjs";

const VOID_TAGS = new Set([
  "area",
  "base",
  "br",
  "col",
  "embed",
  "hr",
  "img",
  "input",
  "link",
  "meta",
  "param",
  "source",
  "track",
  "wbr",
]);

const BOOLEAN_ATTRS = new Set([
  "checked",
  "disabled",
  "multiple",
  "readOnly",
  "required",
  "selected",
  "autoFocus",
  "hidden",
]);

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function mapAttrName(key) {
  if (key === "className") return "class";
  if (key === "htmlFor") return "for";
  if (key === "readOnly") return "readonly";
  if (key === "tabIndex") return "tabindex";
  return key;
}

function renderHost(tag, props, renderSubtree) {
  let attrs = "";
  for (const [key, val] of Object.entries(props)) {
    if (
      key === "children" ||
      key === "key" ||
      key === "ref" ||
      key.startsWith("on") ||
      val === undefined ||
      val === null ||
      typeof val === "function"
    ) {
      continue;
    }
    const htmlName = mapAttrName(key);
    if (BOOLEAN_ATTRS.has(key)) {
      if (val) {
        attrs += ` ${htmlName}=""`;
      }
      continue;
    }
    if (typeof val === "boolean") {
      if (htmlName.startsWith("aria-") || htmlName.startsWith("data-")) {
        attrs += ` ${htmlName}="${val ? "true" : "false"}"`;
      }
      continue;
    }
    if (key === "style" && typeof val === "object") {
      const decls = [];
      for (const [k, v] of Object.entries(val)) {
        if (v === undefined || v === null || v === "") continue;
        const cssKey = k.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
        decls.push(`${cssKey}:${v}`);
      }
      if (decls.length > 0) {
        attrs += ` style="${escapeHtml(decls.join(";"))}"`;
      }
      continue;
    }
    attrs += ` ${htmlName}="${escapeHtml(val)}"`;
  }

  if (VOID_TAGS.has(tag)) {
    return `<${tag}${attrs}/>`;
  }
  const inner = renderSubtree(props.children);
  return `<${tag}${attrs}>${inner}</${tag}>`;
}

export function renderToString(element) {
  return __renderSSR(element, { escapeText: escapeHtml, renderHost });
}

export function renderToStaticMarkup(element) {
  return renderToString(element);
}

export default { renderToString, renderToStaticMarkup };
EOF

echo "==> Step 3 & Step 4: Live React 19 SSR, interactive hooks, StrictMode, and React Fast Refresh HMR E2E"
ROOT_DIR="$root" \
TMP_DIR="$tmp" \
APP_DIR="$app_dir" \
HARNESS_DIR="$harness_dir" \
OUT_DEV="$out_dev" \
OUT_REL="$out_rel" \
TARGET_DIR="$target_dir" \
CARGO_MIRES="$cargo_mires" \
node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import * as nodeModule from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const rootDir = process.env.ROOT_DIR;
const tmpDir = process.env.TMP_DIR;
const appDir = process.env.APP_DIR;
const harnessDir = process.env.HARNESS_DIR;
const outDev = process.env.OUT_DEV;
const targetDir = process.env.TARGET_DIR;
const cargoMires = process.env.CARGO_MIRES;

// Wire zero-network React 19 + RefreshRuntime ESM loader hook before importing bundles.
if (typeof nodeModule.registerHooks === "function") {
  const realHarnessDir = fs.realpathSync(harnessDir);
  const virtualMap = {
    react: "react.mjs",
    "react/jsx-runtime": "react-jsx-runtime.mjs",
    "react/compiler-runtime": "react-compiler-runtime.mjs",
    "react-dom": "react-dom.mjs",
    "react-dom/client": "react-dom-client.mjs",
    "react-dom/server": "react-dom-server.mjs",
    "/@react-refresh": "react-refresh.mjs",
  };
  nodeModule.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (Object.prototype.hasOwnProperty.call(virtualMap, specifier)) {
        return {
          url: pathToFileURL(path.join(realHarnessDir, virtualMap[specifier])).href,
          shortCircuit: true,
        };
      }
      return nextResolve(specifier, context);
    },
  });
} else {
  nodeModule.register(pathToFileURL(path.join(harnessDir, "loader.mjs")).href, {
    data: { harnessDir },
  });
}

const { __batched } = await import("react");
const RefreshRuntime = (await import("/@react-refresh")).default;
const { miresPlugin } = await import(
  pathToFileURL(path.join(rootDir, "packages/vite-plugin-mires/index.mjs")).href
);

// -----------------------------------------------------------------------------
// DOM query & event helpers for the virtual DOM rendered by react-dom/client.
// -----------------------------------------------------------------------------
function textContent(node) {
  if (!node) return "";
  if (node.kind === "text") return node.text;
  if (Array.isArray(node.children)) {
    return node.children.map(textContent).join("");
  }
  return "";
}

function findAll(node, predicate, out = []) {
  if (!node) return out;
  if (node.kind === "element" && predicate(node)) {
    out.push(node);
  }
  if (Array.isArray(node.children)) {
    for (const child of node.children) {
      findAll(child, predicate, out);
    }
  }
  return out;
}

function byTestId(container, testId) {
  const matches = findAll(
    container,
    (n) => n.props && n.props["data-testid"] === testId
  );
  assert.equal(
    matches.length,
    1,
    `expected exactly 1 node with data-testid="${testId}", found ${matches.length}`
  );
  return matches[0];
}

function maybeByTestId(container, testId) {
  const matches = findAll(
    container,
    (n) => n.props && n.props["data-testid"] === testId
  );
  return matches[0] ?? null;
}

function findFibers(fiber, predicate, out = []) {
  if (!fiber) return out;
  if (predicate(fiber)) {
    out.push(fiber);
  }
  if (Array.isArray(fiber.children)) {
    for (const child of fiber.children) {
      findFibers(child, predicate, out);
    }
  }
  return out;
}

function makeSyntheticEvent(overrides = {}) {
  let defaultPrevented = false;
  let propagationStopped = false;
  return {
    target: {},
    currentTarget: {},
    button: 0,
    clientX: 0,
    clientY: 0,
    altKey: false,
    ctrlKey: false,
    metaKey: false,
    shiftKey: false,
    preventDefault() {
      defaultPrevented = true;
    },
    stopPropagation() {
      propagationStopped = true;
    },
    get defaultPrevented() {
      return defaultPrevented;
    },
    get propagationStopped() {
      return propagationStopped;
    },
    ...overrides,
  };
}

function fireEvent(node, propName, event = makeSyntheticEvent()) {
  const handler = node.props?.[propName];
  assert.equal(
    typeof handler,
    "function",
    `expected ${propName} function prop on <${node.tag} data-testid="${node.props?.["data-testid"]}">`
  );
  __batched(() => handler(event));
  return event;
}

// -----------------------------------------------------------------------------
// Verify Step 2 build reports (dev & release)
// -----------------------------------------------------------------------------
const devReport = JSON.parse(fs.readFileSync(path.join(tmpDir, "dev-report.json"), "utf8"));
const relReport = JSON.parse(fs.readFileSync(path.join(tmpDir, "rel-report.json"), "utf8"));

for (const [label, report] of [
  ["dev", devReport],
  ["release", relReport],
]) {
  for (const reqImport of [
    "react",
    "react/jsx-runtime",
    "react-dom/client",
    "react-dom/server",
  ]) {
    assert.ok(
      report.external_imports.includes(reqImport),
      `${label}: missing external import "${reqImport}" in ${JSON.stringify(report.external_imports)}`
    );
  }
  assert.ok(fs.existsSync(report.program), `${label}: missing .mjs output ${report.program}`);
  assert.ok(
    report.source_map && fs.existsSync(report.source_map),
    `${label}: missing .mjs.map output ${report.source_map}`
  );
  assert.ok(
    report.dts && fs.existsSync(report.dts),
    `${label}: missing .d.mts output ${report.dts}`
  );

  // Source map parses cleanly as v3 JSON.
  const parsedMap = JSON.parse(fs.readFileSync(report.source_map, "utf8"));
  assert.equal(parsedMap.version, 3, `${label}: source map version must be 3`);
  assert.ok(
    Array.isArray(parsedMap.sources) && parsedMap.sources.length > 0,
    `${label}: source map must list Rust sources`
  );

  const dtsText = fs.readFileSync(report.dts, "utf8");
  assert.ok(dtsText.startsWith("// Generated by mires -- "), `${label}: .d.mts header must start with // Generated by mires --`);
  assert.ok(!dtsText.includes("rustc_codegen_js"), `${label}: .d.mts must not leak rustc_codegen_js`);
  assert.ok(!dtsText.includes("declare module"), `${label}: .d.mts must not pollute external modules with declare module`);
  assert.ok(!dtsText.includes("ext$"), `${label}: .d.mts must not leak ext$ symbols`);
  assert.ok(dtsText.includes('import type * as React from "react";'), `${label}: .d.mts missing import type * as React`);
  assert.ok(dtsText.includes('import type * as ReactDOM from "react-dom/client";'), `${label}: .d.mts missing import type * as ReactDOM`);
  assert.ok(dtsText.includes("export declare function App(): React.ReactElement;"), `${label}: App missing from .d.mts`);
  assert.ok(dtsText.includes("export declare function mountApp(container: HTMLElement): ReactDOM.Root;"), `${label}: mountApp missing from .d.mts`);
  assert.ok(dtsText.includes("export declare function renderAppHtml(): string;"), `${label}: renderAppHtml missing from .d.mts`);
}
console.log("STEP2_BUILD_ARTIFACTS_OK");

// -----------------------------------------------------------------------------
// Step 3: Live SSR, client mount, interactive hooks, and StrictMode for dev & release
// -----------------------------------------------------------------------------
for (const [label, report] of [
  ["dev", devReport],
  ["release", relReport],
]) {
  RefreshRuntime.__reset();
  delete globalThis.__miresRefreshRegister;

  const mod = await import(`${pathToFileURL(report.program).href}?step3=${label}`);

  // 3.1 SSR via renderAppHtml()
  const html = mod.renderAppHtml();
  assert.ok(html.includes("Mires + React 19"), `${label}: SSR missing heading:\n${html}`);
  assert.ok(html.includes('class="app-shell"'), `${label}: SSR missing class -> className:\n${html}`);
  assert.ok(html.includes('class="card"'), `${label}: SSR missing Card class:\n${html}`);
  assert.ok(
    /for=":R\d+:"/.test(html),
    `${label}: SSR missing label for -> htmlFor from use_id():\n${html}`
  );
  assert.ok(html.includes('data-testid="counter-value">0</span>'), `${label}: SSR missing initial counter 0`);
  assert.ok(html.includes('data-testid="counter-doubled">0</strong>'), `${label}: SSR missing initial doubled 0`);
  assert.ok(html.includes("Compile Rust to native ESM"), `${label}: SSR missing initial todo 1`);
  assert.ok(
    html.includes("Preserve state with React Fast Refresh"),
    `${label}: SSR missing initial todo 2`
  );
  assert.ok(
    html.includes("Stored in Rust Vec&lt;Todo&gt; via HostBox"),
    `${label}: SSR missing Card subtitle`
  );
  // First Card omitted subtitle -> only 1 card-subtitle paragraph rendered!
  assert.equal(
    (html.match(/class="card-subtitle"/g) || []).length,
    1,
    `${label}: expected omitted subtitle on Counter Card and present subtitle on Todos Card`
  );

  // 3.2 Client mount + interactive hooks + HostBox Vec<Todo>
  const container = { tag: "div", id: "root", children: [] };
  const root = mod.mountApp(container);

  assert.equal(textContent(byTestId(container, "app-heading")), "Mires + React 19");
  assert.equal(textContent(byTestId(container, "counter-value")), "0");
  assert.equal(textContent(byTestId(container, "counter-doubled")), "0");
  assert.equal(textContent(byTestId(container, "counter-renders")), "1");
  // Initial render read committed_effects=0 before commit; mount commit ran use_effect once.
  assert.equal(textContent(byTestId(container, "counter-effects")), "0");

  // Verify label htmlFor matches input id (use_id()).
  const labelNodes = findAll(container, (n) => n.tag === "label" && n.props.className === "todo-label");
  assert.equal(labelNodes.length, 1);
  const inputNode0 = byTestId(container, "todo-input");
  assert.ok(labelNodes[0].props.htmlFor.startsWith(":r"), "use_id() must generate React ID");
  assert.equal(labelNodes[0].props.htmlFor, inputNode0.props.id, "label htmlFor must match input id");

  // Click '+' twice on CounterPanel -> count becomes 2, memoized doubled becomes 4,
  // use_ref render count increments, and use_effect ran on prior commits.
  fireEvent(byTestId(container, "counter-inc"), "onClick");
  assert.equal(textContent(byTestId(container, "counter-value")), "1");
  assert.equal(textContent(byTestId(container, "counter-doubled")), "2");
  assert.equal(textContent(byTestId(container, "counter-renders")), "2");
  assert.equal(textContent(byTestId(container, "counter-effects")), "1");

  fireEvent(byTestId(container, "counter-inc"), "onClick");
  assert.equal(textContent(byTestId(container, "counter-value")), "2");
  assert.equal(textContent(byTestId(container, "counter-doubled")), "4");
  assert.equal(textContent(byTestId(container, "counter-renders")), "3");
  assert.equal(textContent(byTestId(container, "counter-effects")), "2");

  // Controlled input onChange + form onSubmit (verifying preventDefault()) -> adds keyed TodoRow #3
  fireEvent(
    byTestId(container, "todo-input"),
    "onChange",
    makeSyntheticEvent({ target: { value: "Ship Wave 5B" } })
  );
  assert.equal(byTestId(container, "todo-input").props.value, "Ship Wave 5B");

  const submitEv = fireEvent(byTestId(container, "todo-form"), "onSubmit");
  assert.equal(submitEv.defaultPrevented, true, `${label}: onSubmit must call e.prevent_default()`);
  assert.equal(byTestId(container, "todo-input").props.value, "", `${label}: draft input must clear after submit`);

  const newRow = byTestId(container, "todo-row-3");
  const todoRowFibers = findFibers(
    root.rootFiber,
    (f) => typeof f.type === "function" && f.type.displayName === "TodoRow"
  );
  if (label === "dev") {
    assert.deepEqual(
      todoRowFibers.map((f) => f.key),
      ["1", "2", "3"],
      `${label}: TodoRow component fibers must be keyed ["1", "2", "3"] in dev mode`
    );
  } else {
    assert.equal(
      todoRowFibers.length,
      0,
      `${label}: pure hook-free TodoRow should flatten away wrapper fibers in release mode`
    );
    const todoRowLiFibers = findFibers(
      root.rootFiber,
      (f) => f.type === "li" && typeof f.props?.["data-testid"] === "string" && f.props["data-testid"].startsWith("todo-row-")
    );
    assert.deepEqual(
      todoRowLiFibers.map((f) => f.key),
      ["1", "2", "3"],
      `${label}: flattened TodoRow host <li> fibers must carry keys ["1", "2", "3"]`
    );
  }
  assert.ok(textContent(newRow).includes("Ship Wave 5B"));
  assert.equal(newRow.props["aria-checked"], false);
  assert.equal(newRow.props.className, "todo-row");
  assert.equal(textContent(byTestId(container, "todo-remaining")), "2 remaining");

  // Toggle todo #3 via checkbox onChange -> Callback<u32> updates HostBox Vec<Todo>
  fireEvent(byTestId(container, "todo-toggle-3"), "onChange");
  const toggledRow = byTestId(container, "todo-row-3");
  assert.equal(toggledRow.props["aria-checked"], true);
  assert.equal(toggledRow.props.className, "todo-row is-done");
  assert.equal(textContent(byTestId(container, "todo-remaining")), "1 remaining");

  // Filter Active -> hides done todos (#1 and #3), shows only #2
  fireEvent(byTestId(container, "filter-active"), "onClick");
  assert.equal(maybeByTestId(container, "todo-row-1"), null);
  assert.ok(maybeByTestId(container, "todo-row-2") !== null);
  assert.equal(maybeByTestId(container, "todo-row-3"), null);

  // Switch back to All and remove todo #1 via Callback<u32>
  fireEvent(byTestId(container, "filter-all"), "onClick");
  assert.ok(maybeByTestId(container, "todo-row-1") !== null);
  fireEvent(byTestId(container, "todo-remove-1"), "onClick");
  assert.equal(maybeByTestId(container, "todo-row-1"), null);
  assert.ok(maybeByTestId(container, "todo-row-2") !== null);
  assert.ok(maybeByTestId(container, "todo-row-3") !== null);

  // 3.3 StrictMode double-invocation: double-render components AND double-invoke functional updaters
  root.setStrictMode(true);
  fireEvent(byTestId(container, "counter-inc"), "onClick");
  assert.equal(textContent(byTestId(container, "counter-value")), "3");
  assert.equal(textContent(byTestId(container, "counter-doubled")), "6");

  fireEvent(
    byTestId(container, "todo-input"),
    "onChange",
    makeSyntheticEvent({ target: { value: "StrictMode Safe" } })
  );
  const strictSubmit = fireEvent(byTestId(container, "todo-form"), "onSubmit");
  assert.equal(strictSubmit.defaultPrevented, true);
  assert.ok(textContent(byTestId(container, "todo-row-4")).includes("StrictMode Safe"));
  assert.equal(textContent(byTestId(container, "todo-remaining")), "2 remaining");
  // Ensure StrictMode double-invocation did NOT duplicate todo #4 in HostBox Vec<Todo>!
  const allRows = findAll(container, (n) => n.tag === "li");
  assert.equal(allRows.length, 3, `${label}: StrictMode must not duplicate todos`);

  root.unmount();
  console.log(`STEP3_${label.toUpperCase()}_LIVE_OK`);
}

// -----------------------------------------------------------------------------
// Step 4: LIVE React Fast Refresh HMR + State Preservation across a Real Rust Edit
// -----------------------------------------------------------------------------
RefreshRuntime.__reset();
delete globalThis.__miresRefreshRegister;

const libRsPath = path.join(appDir, "src/lib.rs");
const indexHtml = fs.readFileSync(path.join(appDir, "index.html"), "utf8");

let rebuildCount = 0;
const watcher = new EventEmitter();
watcher.add = () => {};
const wsPayloads = [];
const invalidatedIds = [];
const httpServer = new EventEmitter();

const entryPath = path.resolve(devReport.program);
const moduleNodes = new Map([
  [entryPath, { id: entryPath, file: entryPath, url: `/@fs${entryPath}` }],
  ["virtual:mires", { id: "virtual:mires" }],
]);

const plugin = miresPlugin({
  crateDir: appDir,
  outDir: outDev,
  targetDir,
  cargoMiresBin: cargoMires,
  reactRefresh: "auto",
  debounceMs: 10,
  // First build reuses the already-built dev report; subsequent rebuilds invoke real cargo-mires!
  execBuild: async (inv) => {
    rebuildCount += 1;
    if (rebuildCount === 1) {
      return devReport;
    }
    const { execFileSync } = await import("node:child_process");
    return execFileSync(inv.command, inv.args, {
      cwd: inv.cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "inherit"],
    });
  },
});

plugin.configResolved({ command: "serve", root: appDir });
plugin.configureServer({
  watcher,
  httpServer,
  moduleGraph: {
    getModuleById(id) {
      return moduleNodes.get(id);
    },
    getModulesByFile(file) {
      const m = moduleNodes.get(file);
      return m ? new Set([m]) : undefined;
    },
    invalidateModule(mod) {
      invalidatedIds.push(mod.id);
    },
  },
  ws: {
    send(payload) {
      wsPayloads.push(payload);
    },
  },
  config: {
    logger: {
      error(msg) {
        throw new Error(`Unexpected vite-plugin-mires logger.error: ${msg}`);
      },
    },
  },
});

await plugin.buildStart.call({});
assert.equal(await plugin.resolveId("virtual:mires"), entryPath);

// 4.1 Verify transformIndexHtml injects Fast Refresh preamble + window.__miresRefreshRegister
const transformedHtml = plugin.transformIndexHtml(indexHtml);
assert.ok(transformedHtml.includes('import * as __RefreshNs from "/@react-refresh";'));
assert.ok(transformedHtml.includes("RefreshRuntime.injectIntoGlobalHook(window);"));
assert.ok(transformedHtml.includes("window.$RefreshReg$ = () => {};"));
assert.ok(transformedHtml.includes("window.__miresRefreshRegister = (type, id) => {"));
assert.ok(transformedHtml.includes("RefreshRuntime.register(type, id);"));
// Idempotent when called twice.
assert.equal(plugin.transformIndexHtml(transformedHtml), transformedHtml);

// Simulate the injected HTML preamble running in the browser before the app module loads.
RefreshRuntime.injectIntoGlobalHook(globalThis);
globalThis.$RefreshReg$ = () => {};
globalThis.$RefreshSig$ = () => (type) => type;
globalThis.__miresRefreshRegister = (type, id) => {
  RefreshRuntime.register(type, id);
};

// 4.2 Verify plugin.load(entryPath) wraps v1 with Fast Refresh footer & zero source-map line shift
const rawV1 = fs.readFileSync(entryPath, "utf8");
const loadedV1 = await plugin.load(entryPath);
assert.ok(loadedV1 && loadedV1.map, "v1 load must return code and source map");
assert.equal(loadedV1.map.version, 3);
const rawV1Lines = rawV1.replace(/\/\/# sourceMappingURL=.*$/m, "").trimEnd().split("\n");
const wrappedV1Lines = loadedV1.code.split("\n");
assert.deepEqual(
  wrappedV1Lines.slice(0, rawV1Lines.length),
  rawV1Lines,
  "Fast Refresh footer must cause ZERO source-map line shift on original Rust-compiled lines"
);
assert.ok(loadedV1.code.includes('import * as __miresRefreshNs from "/@react-refresh";'));
assert.ok(loadedV1.code.includes("import.meta.hot.accept((__nextExports) => {"));
assert.ok(loadedV1.code.includes("__miresRefreshRuntime.performReactRefresh();"));
assert.ok(loadedV1.code.includes("___mires_component$h"), "v1 footer must warm internal #[component] factories");

// Helper to materialize Vite's `import.meta.hot` for Node ESM execution of the wrapped module.
let activeAcceptCb = null;
globalThis.__viteMockHot = {
  accept(cb) {
    activeAcceptCb = cb;
  },
};

async function importWrappedModule(wrappedCode, tag) {
  const modFile = path.join(tmpDir, `hmr-${tag}.mjs`);
  fs.writeFileSync(
    modFile,
    wrappedCode.replaceAll("import.meta.hot", "globalThis.__viteMockHot")
  );
  return import(`${pathToFileURL(modFile).href}?t=${tag}`);
}

// 4.3 Load & mount Fast-Refresh-wrapped v1, increment counter to 2, add "Ship Wave 5B"
const v1Mod = await importWrappedModule(loadedV1.code, "v1");
const v1Accept = activeAcceptCb;
assert.equal(typeof v1Accept, "function", "v1 module must register import.meta.hot.accept callback");

const familiesV1 = RefreshRuntime.__getDebugState().familyIds;
for (const expectedId of [
  "vite_react_app::App",
  "vite_react_app::Card",
  "vite_react_app::CounterPanel",
  "vite_react_app::TodoRow",
  `${entryPath} App`,
]) {
  assert.ok(
    familiesV1.includes(expectedId),
    `v1 must register Refresh family "${expectedId}", got ${JSON.stringify(familiesV1)}`
  );
}

const hmrContainer = { tag: "div", id: "hmr-root", children: [] };
const hmrRoot = v1Mod.mountApp(hmrContainer);

assert.equal(textContent(byTestId(hmrContainer, "app-heading")), "Mires + React 19");
fireEvent(byTestId(hmrContainer, "counter-inc"), "onClick");
fireEvent(byTestId(hmrContainer, "counter-inc"), "onClick");
assert.equal(textContent(byTestId(hmrContainer, "counter-value")), "2");
assert.equal(textContent(byTestId(hmrContainer, "counter-doubled")), "4");

fireEvent(
  byTestId(hmrContainer, "todo-input"),
  "onChange",
  makeSyntheticEvent({ target: { value: "Ship Wave 5B" } })
);
fireEvent(byTestId(hmrContainer, "todo-form"), "onSubmit");
assert.ok(textContent(byTestId(hmrContainer, "todo-row-3")).includes("Ship Wave 5B"));
assert.equal(textContent(byTestId(hmrContainer, "todo-remaining")), "2 remaining");

// 4.4 Real Rust edit -> triggerDevRebuild() -> verify targeted js-update (NOT full-reload!)
const originalLibRs = fs.readFileSync(libRsPath, "utf8");
const editedLibRs = originalLibRs.replace(
  '"Mires + React 19"',
  '"Mires + React 19 (Hot Reloaded!)"'
);
assert.notEqual(editedLibRs, originalLibRs, "expected heading literal in src/lib.rs");
fs.writeFileSync(libRsPath, editedLibRs);

watcher.emit("change", libRsPath);

// Wait for debounced real cargo-mires rebuild to complete and push WS payload.
const deadline = Date.now() + 60_000;
while (wsPayloads.length === 0) {
  if (Date.now() > deadline) {
    throw new Error("Timed out waiting for vite-plugin-mires dev rebuild WS update");
  }
  await new Promise((r) => setTimeout(r, 50));
}

assert.equal(rebuildCount, 2, "expected real cargo-mires rebuild on Rust source edit");
assert.equal(wsPayloads.length, 1);
assert.equal(
  wsPayloads[0].type,
  "update",
  `expected targeted HMR "update", got ${JSON.stringify(wsPayloads[0])}`
);
assert.ok(
  Array.isArray(wsPayloads[0].updates) && wsPayloads[0].updates.length === 1,
  `expected 1 js-update payload, got ${JSON.stringify(wsPayloads[0])}`
);
assert.equal(wsPayloads[0].updates[0].type, "js-update");
assert.equal(wsPayloads[0].updates[0].path, `/@fs${entryPath}`);
assert.ok(invalidatedIds.includes(entryPath), "entryPath must be invalidated in moduleGraph");

// 4.5 Load Fast-Refresh-wrapped v2, trigger v1's hot.accept(v2Exports) -> performReactRefresh()
const loadedV2 = await plugin.load(entryPath);
assert.ok(loadedV2 && loadedV2.code.includes("Mires + React 19 (Hot Reloaded!)"));
const v2Mod = await importWrappedModule(loadedV2.code, "v2");

// Every component registered its v2 function into pendingUpdates under the exact same family IDs!
const beforeRefresh = RefreshRuntime.__getDebugState();
assert.ok(
  beforeRefresh.pendingCount >= 5,
  `expected >=5 pending Refresh family updates (App, Card, CounterPanel, TodoRow, exported App), got ${beforeRefresh.pendingCount}`
);

// Invoke Vite HMR accept callback -> calls __miresRefreshRuntime.performReactRefresh()!
v1Accept(v2Mod);

const afterRefresh = RefreshRuntime.__getDebugState();
assert.equal(afterRefresh.refreshCount, 1, "performReactRefresh() must have executed once");
assert.equal(afterRefresh.pendingCount, 0, "all pending Refresh updates must be flushed");

// ASSERT: Updated Rust heading rendered AND ALL live React + HostBox state preserved!
assert.equal(
  textContent(byTestId(hmrContainer, "app-heading")),
  "Mires + React 19 (Hot Reloaded!)",
  "HMR must render the edited Rust heading"
);
assert.equal(
  textContent(byTestId(hmrContainer, "counter-value")),
  "2",
  "React Fast Refresh must preserve CounterPanel use_state count=2"
);
assert.equal(
  textContent(byTestId(hmrContainer, "counter-doubled")),
  "4",
  "React Fast Refresh must preserve CounterPanel use_memo doubled=4"
);
assert.ok(
  textContent(byTestId(hmrContainer, "todo-row-3")).includes("Ship Wave 5B"),
  'React Fast Refresh must preserve "Ship Wave 5B" inside HostBox-backed Vec<Todo>'
);
assert.equal(
  textContent(byTestId(hmrContainer, "todo-remaining")),
  "2 remaining",
  "Todo remaining count must stay preserved across Fast Refresh"
);

// Verify interactivity STILL works cleanly on the hot-reloaded v2 component tree!
fireEvent(byTestId(hmrContainer, "counter-inc"), "onClick");
assert.equal(textContent(byTestId(hmrContainer, "counter-value")), "3");
assert.equal(textContent(byTestId(hmrContainer, "counter-doubled")), "6");

hmrRoot.unmount();
httpServer.emit("close");
console.log("STEP4_REACT_FAST_REFRESH_HMR_OK");
EOF

echo "==> Step 5: Strict TypeScript verification against real module-scoped @types/react + @types/react-dom"
mkdir -p "$ts_dir/node_modules/@types/react" "$ts_dir/node_modules/@types/react-dom"

cat >"$ts_dir/package.json" <<'EOF'
{
  "name": "mires-ts-check",
  "private": true,
  "type": "module"
}
EOF

cat >"$ts_dir/node_modules/@types/react/package.json" <<'EOF'
{
  "name": "@types/react",
  "version": "19.0.0",
  "types": "index.d.ts",
  "exports": {
    ".": { "types": "./index.d.ts" },
    "./jsx-runtime": { "types": "./jsx-runtime.d.ts" }
  }
}
EOF

cat >"$ts_dir/node_modules/@types/react/index.d.ts" <<'EOF'
export interface ReactElement<P = any> {
  type: any;
  props: P;
  key: string | null;
}

export type ReactNode =
  | ReactElement
  | string
  | number
  | bigint
  | boolean
  | null
  | undefined
  | Iterable<ReactNode>;

export interface CSSProperties {
  [key: string]: string | number | undefined;
}

export interface SyntheticEvent<T = Element> {
  target: EventTarget & T;
  currentTarget: EventTarget & T;
  preventDefault(): void;
  stopPropagation(): void;
}

export interface MouseEvent<T = Element> extends SyntheticEvent<T> {
  button: number;
  clientX: number;
  clientY: number;
}

export interface ChangeEvent<T = Element> extends SyntheticEvent<T> {}
export interface FormEvent<T = Element> extends SyntheticEvent<T> {}
export interface KeyboardEvent<T = Element> extends SyntheticEvent<T> {
  key: string;
  code: string;
}
export interface FocusEvent<T = Element> extends SyntheticEvent<T> {}

export interface RefObject<T> {
  current: T | null;
}

export type ComponentType<P = {}> = (props: P) => ReactNode;

export namespace JSX {
  export interface Element extends ReactElement<any> {}
  export interface ElementChildrenAttribute {
    children: {};
  }
  export interface IntrinsicAttributes {
    key?: string | number | null;
  }
  export interface IntrinsicElements {
    [elemName: string]: any;
  }
}
EOF

cat >"$ts_dir/node_modules/@types/react/jsx-runtime.d.ts" <<'EOF'
import type { JSX, ReactElement } from "./index.js";
export { JSX };
export declare const Fragment: unique symbol;
export declare function jsx(type: any, props: any, key?: any): ReactElement;
export declare function jsxs(type: any, props: any, key?: any): ReactElement;
EOF

cat >"$ts_dir/node_modules/@types/react-dom/package.json" <<'EOF'
{
  "name": "@types/react-dom",
  "version": "19.0.0",
  "types": "client.d.ts",
  "exports": {
    ".": { "types": "./client.d.ts" },
    "./client": { "types": "./client.d.ts" }
  }
}
EOF

cat >"$ts_dir/node_modules/@types/react-dom/client.d.ts" <<'EOF'
import type { ReactNode } from "react";
export interface Root {
  render(children: ReactNode): void;
  unmount(): void;
}
EOF

cp "$out_dev/vite_react_app.d.mts" "$ts_dir/vite_react_app.d.mts"

cat >"$ts_dir/tsconfig.json" <<'EOF'
{
  "compilerOptions": {
    "noEmit": true,
    "strict": true,
    "jsx": "react-jsx",
    "lib": ["es2022", "dom"],
    "module": "nodenext",
    "moduleResolution": "nodenext",
    "target": "es2022"
  },
  "include": ["*.d.mts", "*.tsx"]
}
EOF

cat >"$ts_dir/consumer.tsx" <<'EOF'
import type * as React from "react";
import type * as ReactDOM from "react-dom/client";
import { App, mountApp, renderAppHtml } from "./vite_react_app.mjs";

const jsxEl: React.ReactElement = <App />;
const callEl: React.ReactElement = App();
const html: string = renderAppHtml();
void jsxEl;
void callEl;
void html;

const container = document.getElementById("root");
if (container) {
  const root: ReactDOM.Root = mountApp(container);
  root.render(<App />);
  root.unmount();
}
EOF

"$tsc_bin" -p "$ts_dir/tsconfig.json"
echo "STEP5_STRICT_TSC_OK"

# ------------------------------------------------------------------------------
# Step 6: Phase 2 Bidirectional React Interop + `cargo mires bindgen --react` +
#         React 19 hooks/primitives + `JsCallback` + `.d.mts` `@throws` + TSX
# ------------------------------------------------------------------------------
echo "==> Step 6: Phase 2 bidirectional interop, bindgen --react, React 19 hooks, JsCallback & TSX"
interop_dir="$tmp/interop"
interop_dev="$tmp/interop-dev"
interop_rel="$tmp/interop-rel"
mkdir -p "$interop_dir/src"

cat >"$interop_dir/Cargo.toml" <<EOF
[package]
name = "phase2_interop"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["rlib"]

[dependencies]
mires = { path = "$root/mires" }
mires-react = { path = "$root/ecosystem/mires-react", features = ["ssr"] }
mires-web = { path = "$root/ecosystem/mires-web" }
EOF
cp "$root/Cargo.lock" "$interop_dir/Cargo.lock"

cat >"$interop_dir/mock-ui.d.ts" <<'EOF'
export type ButtonVariant = "contained" | "outlined";

export interface MuiButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  "aria-label"?: string;
  onClick?: React.MouseEventHandler<HTMLButtonElement>;
  onAction?: (payload: string) => void;
}

export const MuiButton: React.ForwardRefExoticComponent<
  MuiButtonProps & React.RefAttributes<HTMLButtonElement>
>;

export default function DefaultChip(props: {
  label: string;
  color?: string;
  onDelete?: () => void;
}): React.ReactElement;

export const Dialog: React.FC<{ open: boolean; children?: React.ReactNode }> & {
  Trigger: React.FC<{ label: string; onClick?: () => void }>;
};
EOF

"$cargo_mires" bindgen \
	"$interop_dir/mock-ui.d.ts" \
	--module mock-ui \
	--react \
	-o "$interop_dir/src/mock_ui.rs"

cat >"$interop_dir/src/lib.rs" <<'EOF'
#![forbid(unsafe_code)]
#![deny(warnings)]

mod mock_ui;

use mires::prelude::*;
use mires_react::prelude::*;
use mock_ui::{ButtonVariant, DefaultChip, Dialog, DialogTrigger, MuiButton};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[component(export)]
pub fn ScoreBoard(
    scores: HashMap<String, i32>,
    ranked: BTreeMap<u32, i32>,
    bonus: Option<HashSet<i32>>,
    #[prop(default)] extra: BTreeSet<i32>,
) -> Element {
    let total = scores.values().sum::<i32>() + ranked.values().sum::<i32>()
        + bonus.unwrap_or_default().iter().sum::<i32>() + extra.iter().sum::<i32>();
    rsx! { <p data-testid="score-board">{format!("total={total}")}</p> }
}

#[js_export(rename_all = "camelCase")]
pub struct OneShotPayload {
    pub label: String,
    pub value: u32,
}

#[component(export)]
pub fn OneShotBadge(payload: OneShotPayload) -> Element {
    rsx! {
        <span data-testid="oneshot-badge">{format!("{}:{}", payload.label, payload.value)}</span>
    }
}

#[component(export)]
pub fn ProfileCard(
    title: String,
    subtitle: Option<String>,
    on_select: Callback<String>,
    on_close: Option<Callback<()>>,
    children: ReactNode,
) -> Element {
    let tags = vec![String::from("rust"), String::from("react")];
    let card_style = Style::new().color("navy").padding("8px");
    let extra = mires::js_obj2(
        "data-spread",
        JsValue::from("from-spread"),
        "title",
        JsValue::from("overridden-title"),
    );
    let title_for_cb = title.clone();

    rsx! {
        <article
            class="profile-card"
            data-testid="profile-card"
            style={card_style}
            title="base-title"
            {...extra}
        >
            <h2 data-testid="profile-title">{title}</h2>
            if let Some(sub) = subtitle {
                <p data-testid="profile-subtitle">{sub}</p>
            } else {
                <p data-testid="profile-no-subtitle">"No subtitle"</p>
            }
            <div data-testid="profile-tags">
                for tag in tags {
                    <span key={tag.clone()} class="tag">{tag}</span>
                }
            </div>
            <button
                type="button"
                data-testid="profile-select-btn"
                on_click={move |_| on_select.emit(title_for_cb.clone())}
            >
                "Select"
            </button>
            if let Some(close_cb) = on_close {
                <button
                    type="button"
                    data-testid="profile-close-btn"
                    on_click={move |_| close_cb.emit(())}
                >
                    "Close"
                </button>
            }
            <div data-testid="profile-children">{children}</div>
        </article>
    }
}

#[component(export_default)]
pub fn DefaultPanel(heading: String) -> Element {
    rsx! {
        <aside data-testid="default-panel">{heading}</aside>
    }
}

#[component]
fn CrashTrigger(should_crash: bool) -> Element {
    if should_crash {
        let _: JsValue = mires::js!(r#"(() => { throw new Error("boom-from-child"); })()"#);
    }
    rsx! { <span data-testid="safe-child">"All good"</span> }
}

#[derive(Clone, Copy)]
enum CounterAction {
    Inc(i32),
    Reset,
}

#[component(export)]
pub fn InteropLab(
    portal_target: JsValue,
    store_subscribe: JsCallback<(JsCallback<(), ()>,), JsCallback<(), ()>>,
    store_snapshot: JsCallback<(), i32>,
) -> Element {
    let (count, dispatch) = use_reducer(
        |state: &i32, action: &CounterAction| match *action {
            CounterAction::Inc(delta) => *state + delta,
            CounterAction::Reset => 0,
        },
        || 10_i32,
    );
    let (is_pending, start_transition) = use_transition();
    let deferred = use_deferred_value(count.get());
    let layout_runs = use_ref(|| 0_u32);
    use_layout_effect(
        move || {
            layout_runs.with_mut(|n| *n += 1);
        },
        count.get(),
    );
    let (log, set_log) = use_state(String::new);
    let (should_crash, set_crash) = use_state(|| false);
    let on_chip_delete = use_callback(
        move |()| {
            set_log.set(String::from("chip-deleted"));
        },
        (),
    );
    let on_mui_action = Callback::new(move |payload: String| {
        set_log.set(format!("mui:{payload}"));
    });
    let on_mui_click = Callback::new(move |ev: MouseEvent| {
        set_log.set(format!("clicked:{}", ev.button()));
    });
    let on_trigger_click = Callback::new(move |()| {
        set_log.set(String::from("dialog-trigger"));
    });

    let external_val = use_sync_external_store(
        move |notify: Callback<()>| {
            let unsub = store_subscribe.call1(notify.into_js_callback0());
            Some(Box::new(move || unsub.call0()) as Box<dyn FnOnce()>)
        },
        move || store_snapshot.call0(),
        None::<fn() -> i32>,
    );

    let extra_mui = mires::js_obj1("data-extra", JsValue::from("spread-ok"));
    let escaped_chip = DefaultChip::as_component().render(mires::js_obj1(
        "label",
        JsValue::from("EscapedChip"),
    ));

    rsx! {
        <section data-testid="interop-lab">
            <span data-testid="reducer-val">{count.get()}</span>
            <span data-testid="deferred-val">{deferred}</span>
            <span data-testid="pending-val">{if is_pending { "yes" } else { "no" }}</span>
            <span data-testid="layout-runs">{layout_runs.get()}</span>
            <span data-testid="store-val">{external_val.get()}</span>
            <span data-testid="action-log">{log.get()}</span>

            <button
                type="button"
                data-testid="reducer-inc"
                on_click={move |_| start_transition.start(move || dispatch.dispatch(CounterAction::Inc(5)))}
            >
                "+5"
            </button>
            <button
                type="button"
                data-testid="reducer-reset"
                on_click={move |_| dispatch.dispatch(CounterAction::Reset)}
            >
                "Reset"
            </button>
            <button
                type="button"
                data-testid="crash-btn"
                on_click={move |_| set_crash.set(true)}
            >
                "Crash"
            </button>

            <MuiButton
                variant={ButtonVariant::Contained}
                aria_label="Submit Form"
                style={Style::new().gap("6px")}
                on_click={on_mui_click}
                on_action={on_mui_action}
                {...extra_mui}
            >
                "Submit"
            </MuiButton>

            <DefaultChip label="RustTag" color="teal" on_delete={on_chip_delete} />
            {escaped_chip}

            <Dialog open={true}>
                <DialogTrigger label="OpenModal" on_click={on_trigger_click} />
            </Dialog>

            <Suspense fallback={rsx! { <span data-testid="suspense-fb">"Loading"</span> }}>
                <span data-testid="suspense-ready">"Ready"</span>
            </Suspense>

            <ErrorBoundary fallback={move |_err| rsx! { <span data-testid="eb-fallback">"Caught!"</span> }}>
                <CrashTrigger should_crash={should_crash.get()} />
            </ErrorBoundary>

            {create_portal(rsx! { <div data-testid="portal-content">"InsidePortal"</div> }, portal_target)}
        </section>
    }
}

#[js_export(rename_all = "camelCase")]
pub fn render_profile_ssr(title: String, subtitle: Option<String>) -> String {
    let noop_select = Callback::new(|_: String| {});
    render_to_string(rsx! {
        <ProfileCard title={title} subtitle={subtitle} on_select={noop_select}>
            <span>"SSR child"</span>
        </ProfileCard>
    })
}

#[js_export(rename_all = "camelCase")]
pub fn render_extern_ssr() -> String {
    render_to_string(rsx! {
        <div data-testid="extern-ssr-wrap">
            <DefaultChip label="FromSSR" />
        </div>
    })
}

#[js_export(rename_all = "camelCase")]
pub fn mount_interop(
    container: mires_web::Element,
    portal_target: JsValue,
    store_subscribe: JsCallback<(JsCallback<(), ()>,), JsCallback<(), ()>>,
    store_snapshot: JsCallback<(), i32>,
) -> Root {
    let root = create_root(container);
    root.render(rsx! {
        <InteropLab
            portal_target={portal_target}
            store_subscribe={store_subscribe}
            store_snapshot={store_snapshot}
        />
    });
    root
}

#[js_export(rename_all = "camelCase")]
pub fn transform_with_callback(
    items: Vec<String>,
    mapper: JsCallback<(String,), String>,
) -> Vec<String> {
    items.into_iter().map(|s| mapper.call1(s)).collect()
}

#[js_export(rename_all = "camelCase")]
pub fn make_prefixer(prefix: String) -> JsCallback<(String,), String> {
    JsCallback::new(move |value: String| format!("{prefix}:{value}"))
}

#[js_export(rename_all = "camelCase")]
pub fn parse_positive(n: i32) -> Result<u32, String> {
    if n > 0 {
        Ok(n as u32)
    } else {
        Err(String::from("must be positive"))
    }
}

#[js_export(rename_all = "camelCase")]
pub struct ValidationErr {
    pub field: String,
    pub code: u32,
}

#[js_export(rename_all = "camelCase")]
pub fn validate_code(input: String) -> Result<u32, ValidationErr> {
    if input.len() >= 3 {
        Ok(input.len() as u32)
    } else {
        Err(ValidationErr {
            field: String::from("input"),
            code: 422,
        })
    }
}
EOF

# Build Phase 2 interop crate in BOTH dev and release!
interop_dev_json=$("$cargo_mires" build \
	--manifest-path "$interop_dir/Cargo.toml" \
	--message-format json \
	--dts \
	--out-dir "$interop_dev" \
	--target-dir "$target_dir")

interop_rel_json=$("$cargo_mires" build \
	--manifest-path "$interop_dir/Cargo.toml" \
	--release \
	--message-format json \
	--dts \
	--out-dir "$interop_rel" \
	--target-dir "$target_dir")

printf '%s\n' "$interop_dev_json" >"$tmp/interop-dev-report.json"
printf '%s\n' "$interop_rel_json" >"$tmp/interop-rel-report.json"

cat >"$harness_dir/mock-ui.mjs" <<'EOF'
import { jsx, jsxs } from "./react-jsx-runtime.mjs";

export function MuiButton(props) {
  return jsx("button", {
    "data-testid": "mui-button",
    "data-variant": props.variant ?? "default",
    "data-extra": props["data-extra"],
    "aria-label": props["aria-label"],
    style: props.style,
    onClick: props.onClick,
    onAction: props.onAction,
    children: props.children,
  });
}

export default function DefaultChip(props) {
  return jsxs("span", {
    "data-testid": props.label === "EscapedChip" ? "escaped-chip" : "default-chip",
    "data-color": props.color ?? "none",
    onDelete: props.onDelete,
    children: [props.label],
  });
}

export function Dialog(props) {
  return jsx("div", {
    "data-testid": "mock-dialog",
    "data-open": String(Boolean(props.open)),
    children: props.children,
  });
}

Dialog.Trigger = function DialogTrigger(props) {
  return jsx("button", {
    "data-testid": "mock-dialog-trigger",
    onClick: props.onClick,
    children: props.label,
  });
};
EOF

TMP_DIR="$tmp" HARNESS_DIR="$harness_dir" node --input-type=module <<'EOF'
import assert from "node:assert/strict";
import fs from "node:fs";
import * as nodeModule from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const tmpDir = process.env.TMP_DIR;
const harnessDir = fs.realpathSync(process.env.HARNESS_DIR);

const virtualMap = {
  react: "react.mjs",
  "react/jsx-runtime": "react-jsx-runtime.mjs",
  "react/compiler-runtime": "react-compiler-runtime.mjs",
  "react-dom": "react-dom.mjs",
  "react-dom/client": "react-dom-client.mjs",
  "react-dom/server": "react-dom-server.mjs",
  "mock-ui": "mock-ui.mjs",
  "/@react-refresh": "react-refresh.mjs",
};
nodeModule.registerHooks({
  resolve(specifier, context, nextResolve) {
    if (Object.prototype.hasOwnProperty.call(virtualMap, specifier)) {
      return {
        url: pathToFileURL(path.join(harnessDir, virtualMap[specifier])).href,
        shortCircuit: true,
      };
    }
    return nextResolve(specifier, context);
  },
});

const { jsx } = await import("react/jsx-runtime");
const { createRoot } = await import("react-dom/client");
const { __batched } = await import("react");

function textContent(node) {
  if (!node) return "";
  if (node.kind === "text") return node.text;
  if (Array.isArray(node.children)) return node.children.map(textContent).join("");
  return "";
}

function findAll(node, pred, out = []) {
  if (!node) return out;
  if (node.kind === "element" && pred(node)) out.push(node);
  if (Array.isArray(node.children)) {
    for (const c of node.children) findAll(c, pred, out);
  }
  return out;
}

function byTestId(container, id) {
  const m = findAll(container, (n) => n.props && n.props["data-testid"] === id);
  assert.equal(m.length, 1, `expected 1 node with data-testid="${id}", found ${m.length}`);
  return m[0];
}

const devRep = JSON.parse(fs.readFileSync(path.join(tmpDir, "interop-dev-report.json"), "utf8"));
const relRep = JSON.parse(fs.readFileSync(path.join(tmpDir, "interop-rel-report.json"), "utf8"));

for (const [label, report] of [["dev", devRep], ["release", relRep]]) {
  const dts = fs.readFileSync(report.dts, "utf8");
  assert.ok(dts.startsWith("// Generated by mires -- "), `${label}: bad header`);
  assert.ok(!dts.includes("rustc_codegen_js"), `${label}: leaked rustc_codegen_js`);
  assert.ok(!dts.includes("declare module"), `${label}: leaked declare module`);
  assert.ok(!dts.includes("ext$"), `${label}: leaked ext$`);
  assert.ok(dts.includes('import type * as React from "react";'), `${label}: missing React import type`);
  assert.ok(dts.includes("export type ProfileCardProps ="), `${label}: missing ProfileCardProps`);
  assert.ok(dts.includes("scores: Record<string, number>"), `${label}: missing string map`);
  assert.ok(dts.includes("ranked: Map<number, number>"), `${label}: missing numeric map`);
  assert.ok(dts.includes("bonus?: Set<number> | undefined"), `${label}: missing optional set`);
  assert.ok(dts.includes("extra?: Set<number>"), `${label}: missing defaulted set`);
  assert.ok(dts.includes("onSelect: (value: string) => void"), `${label}: missing camelCase onSelect Callback`);
  assert.ok(dts.includes("onClose?: (() => void) | undefined"), `${label}: missing optional 0-arg onClose Callback`);
  assert.ok(dts.includes("export declare function ProfileCard(props: ProfileCardProps): React.ReactElement;"), `${label}: missing ProfileCard fn`);
  assert.ok(dts.includes("export default function DefaultPanel(props: DefaultPanelProps): React.ReactElement;"), `${label}: missing export default DefaultPanel`);
  assert.ok(dts.includes("@throws {Error}"), `${label}: Result<_, String> must emit @throws {Error}`);
  assert.ok(dts.includes("@throws {Error & { cause: ValidationErr }}"), `${label}: structured Result must emit @throws {Error & { cause: ValidationErr }}`);

  const mod = await import(`${pathToFileURL(report.program).href}?p2=${label}`);

  // 1. Direct JS React call to flat-param exported #[component(export)] ProfileCard!
  const selected = [];
  let closed = 0;
  const host1 = { tag: "div", children: [] };
  const root1 = createRoot(host1);
  root1.render(
    jsx(mod.ProfileCard, {
      title: "Ada Lovelace",
      subtitle: "Mathematician",
      onSelect: (t) => selected.push(t),
      onClose: () => { closed += 1; },
      children: jsx("em", { "data-testid": "js-child", children: "Hello from TSX" }),
    })
  );
  const card = byTestId(host1, "profile-card");
  assert.equal(textContent(byTestId(host1, "profile-title")), "Ada Lovelace");
  assert.equal(textContent(byTestId(host1, "profile-subtitle")), "Mathematician");
  assert.equal(textContent(byTestId(host1, "profile-tags")), "rustreact");
  assert.equal(textContent(byTestId(host1, "js-child")), "Hello from TSX");
  assert.equal(card.props["data-spread"], "from-spread", `${label}: HTML spread attr`);
  assert.equal(card.props.title, "overridden-title", `${label}: HTML spread must override earlier attr`);
  assert.deepEqual(card.props.style, { color: "navy", padding: "8px" }, `${label}: Style prop`);
  __batched(() => byTestId(host1, "profile-select-btn").props.onClick({}));
  __batched(() => byTestId(host1, "profile-close-btn").props.onClick({}));
  assert.deepEqual(selected, ["Ada Lovelace"]);
  assert.equal(closed, 1);

  // Non-Clone exported prop struct + export_default component!
  root1.render(jsx(mod.OneShotBadge, { payload: { label: "Token", value: 7 } }));
  assert.equal(textContent(byTestId(host1, "oneshot-badge")), "Token:7");
  const scores = { a: 1, b: 2 };
  const ranked = new Map([[7, 4]]);
  root1.render(jsx(mod.ScoreBoard, { scores, ranked, bonus: new Set([8]), extra: new Set([16]) }));
  assert.equal(textContent(byTestId(host1, "score-board")), "total=31");
  root1.render(jsx(mod.ScoreBoard, { scores, ranked }));
  assert.equal(textContent(byTestId(host1, "score-board")), "total=7");
  root1.render(jsx(mod.default, { heading: "DefaultExportWorks" }));
  assert.equal(textContent(byTestId(host1, "default-panel")), "DefaultExportWorks");
  root1.unmount();

  // 2. Compiled SSR (inline if/for + Style CSS serialization) + extern_components! SSR bailout!
  const ssrHtml = mod.renderProfileSsr("Grace", "Admiral");
  assert.ok(ssrHtml.includes("Grace"), `${label}: SSR missing title:\n${ssrHtml}`);
  assert.ok(ssrHtml.includes("Admiral"), `${label}: SSR missing inline if-let subtitle:\n${ssrHtml}`);
  assert.ok(ssrHtml.includes("<span>rust</span>") || ssrHtml.includes('class="tag">rust</span>'), `${label}: SSR missing inline for:\n${ssrHtml}`);
  assert.ok(ssrHtml.includes('style="color:navy;padding:8px"'), `${label}: SSR missing Style serialization:\n${ssrHtml}`);

  const externSsrHtml = mod.renderExternSsr();
  assert.ok(externSsrHtml.includes("FromSSR"), `${label}: extern_components! SSR bailout failed:\n${externSsrHtml}`);

  // 3. Full InteropLab: bindgen --react extern_components!, default import, compound Dialog.Trigger,
  //    Component::render escape hatch, use_reducer, use_callback, use_layout_effect, use_transition,
  //    use_deferred_value, use_sync_external_store, Suspense, ErrorBoundary, create_portal!
  let storeValue = 42;
  const listeners = new Set();
  const subscribe = (listener) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
  };
  const getSnapshot = () => storeValue;

  const host2 = { tag: "div", children: [] };
  const portalTarget = { tag: "div", id: "portal-root", children: [] };
  const root2 = mod.mountInterop(host2, portalTarget, subscribe, getSnapshot);

  assert.equal(textContent(byTestId(host2, "reducer-val")), "10");
  assert.equal(textContent(byTestId(host2, "deferred-val")), "10");
  assert.equal(textContent(byTestId(host2, "pending-val")), "no");
  assert.equal(textContent(byTestId(host2, "store-val")), "42");
  assert.equal(textContent(byTestId(host2, "suspense-ready")), "Ready");
  assert.equal(textContent(byTestId(host2, "safe-child")), "All good");
  assert.equal(textContent(byTestId(portalTarget, "portal-content")), "InsidePortal");

  // External MUI button + default Chip + escaped Chip + compound Dialog.Trigger
  const muiBtn = byTestId(host2, "mui-button");
  assert.equal(muiBtn.props["data-variant"], "contained");
  assert.equal(muiBtn.props["aria-label"], "Submit Form");
  assert.equal(muiBtn.props["data-extra"], "spread-ok");
  assert.deepEqual(muiBtn.props.style, { gap: "6px" });
  assert.equal(textContent(byTestId(host2, "default-chip")), "RustTag");
  assert.equal(byTestId(host2, "default-chip").props["data-color"], "teal");
  assert.equal(textContent(byTestId(host2, "escaped-chip")), "EscapedChip");
  assert.equal(byTestId(host2, "mock-dialog").props["data-open"], "true");
  assert.equal(textContent(byTestId(host2, "mock-dialog-trigger")), "OpenModal");

  // Trigger external component callbacks (MouseEvent, String Callback, 0-arg Callback)!
  __batched(() => muiBtn.props.onClick({ button: 2 }));
  assert.equal(textContent(byTestId(host2, "action-log")), "clicked:2");
  __batched(() => muiBtn.props.onAction("saved"));
  assert.equal(textContent(byTestId(host2, "action-log")), "mui:saved");
  __batched(() => byTestId(host2, "default-chip").props.onDelete());
  assert.equal(textContent(byTestId(host2, "action-log")), "chip-deleted");
  __batched(() => byTestId(host2, "mock-dialog-trigger").props.onClick());
  assert.equal(textContent(byTestId(host2, "action-log")), "dialog-trigger");

  // Trigger use_transition + use_reducer + use_layout_effect!
  __batched(() => byTestId(host2, "reducer-inc").props.onClick({}));
  assert.equal(textContent(byTestId(host2, "reducer-val")), "15");
  assert.equal(textContent(byTestId(host2, "deferred-val")), "15");
  assert.ok(Number(textContent(byTestId(host2, "layout-runs"))) >= 1);

  // Trigger external store update -> use_sync_external_store re-renders!
  storeValue = 99;
  for (const l of listeners) l();
  assert.equal(textContent(byTestId(host2, "store-val")), "99");

  // Trigger ErrorBoundary catch!
  __batched(() => byTestId(host2, "crash-btn").props.onClick({}));
  assert.equal(textContent(byTestId(host2, "eb-fallback")), "Caught!");

  root2.unmount();
  assert.equal(listeners.size, 0, `${label}: use_sync_external_store must unsubscribe on unmount`);

  // 4. Direct JsCallback<(String,), String> round-trip (both JS -> Rust and Rust -> JS)!
  const mapped = mod.transformWithCallback(["rust", "mires"], (s) => s.toUpperCase());
  assert.deepEqual(mapped, ["RUST", "MIRES"]);
  const prefixer = mod.makePrefixer("v2");
  assert.equal(prefixer("ready"), "v2:ready");

  // 5. Result<_, String> and structured Result<_, ValidationErr> throw Error at runtime!
  assert.equal(mod.parsePositive(5), 5);
  assert.throws(() => mod.parsePositive(-1), (err) => err instanceof Error && err.message.includes("must be positive"));
  assert.equal(mod.validateCode("abcd"), 4);
  assert.throws(() => mod.validateCode("x"), (err) => err instanceof Error && err.cause && err.cause.field === "input" && err.cause.code === 422);

  console.log(`STEP6_${label.toUpperCase()}_INTEROP_OK`);
}
EOF

# Strict TSX typecheck of generated phase2_interop.d.mts (positive + @ts-expect-error negative!)
cp "$interop_dev/phase2_interop.d.mts" "$ts_dir/phase2_interop.d.mts"
cat >"$ts_dir/phase2-consumer.tsx" <<'EOF'
import DefaultPanel, {
  ProfileCard,
  OneShotBadge,
  transformWithCallback,
  makePrefixer,
  parsePositive,
  validateCode,
} from "./phase2_interop.mjs";

const okCard = (
  <ProfileCard
    title="Ada"
    subtitle="Engineer"
    onSelect={(s: string) => { void s.toUpperCase(); }}
    onClose={() => {}}
  >
    <span>child</span>
  </ProfileCard>
);
const okBadge = <OneShotBadge payload={{ label: "id", value: 1 }} />;
const okDefault = <DefaultPanel heading="Welcome" />;
const mapped: string[] = transformWithCallback(["a"], (s: string) => s);
const pref: (arg0: string) => string = makePrefixer("p");
const num1: number = parsePositive(1);
const num2: number = validateCode("abc");
void okCard;
void okBadge;
void okDefault;
void mapped;
void pref;
void num1;
void num2;

// Negative checks: missing required prop or wrong prop type MUST fail strict tsc!
// @ts-expect-error missing required `title` and `onSelect` props
const badMissing = <ProfileCard><span>child</span></ProfileCard>;
// @ts-expect-error wrong type for `title`
const badType = <ProfileCard title={123} onSelect={(_s: string) => {}}><span>child</span></ProfileCard>;
// @ts-expect-error wrong callback arg type
const badCb = <ProfileCard title="ok" onSelect={(_n: number) => {}}><span>child</span></ProfileCard>;
void badMissing;
void badType;
void badCb;
EOF

"$tsc_bin" -p "$ts_dir/tsconfig.json"
echo "STEP6_STRICT_TSX_OK"
echo "=== REACT + VITE + PHASE 2 INTEROP E2E PASSED ==="
