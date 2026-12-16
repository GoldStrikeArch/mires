import { Fragment, jsx } from "./jsx-runtime.mjs";

export { Fragment };
export const StrictMode = Symbol.for("react.strict_mode");
const CONTEXT_TYPE = Symbol.for("react.context");
const MEMO_CACHE_SENTINEL = Symbol.for("react.memo_cache_sentinel");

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

export function createElement(type, props, ...children) {
  const nextProps = props ? { ...props } : {};
  let key = null;
  if (Object.prototype.hasOwnProperty.call(nextProps, "key")) {
    key = nextProps.key !== undefined && nextProps.key !== null ? String(nextProps.key) : null;
    delete nextProps.key;
  }
  if (children.length === 1) {
    nextProps.children = children[0];
  } else if (children.length > 1) {
    nextProps.children = children;
  }
  return jsx(type, nextProps, key);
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

export function useLayoutEffect(effect, deps) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useLayoutEffect called outside render");
  }
  return activeDispatcher.useLayoutEffect(effect, deps);
}

export function useMemo(factory, deps) {
  if (!activeDispatcher) {
    throw new Error("Invalid hook call: useMemo called outside render");
  }
  return activeDispatcher.useMemo(factory, deps);
}

export function useCallback(fn, deps) {
  return useMemo(() => fn, deps);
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
    for (let i = 0; i < raw.length; i += 1) {
      const sub = normalizeChildren(raw[i]);
      for (let j = 0; j < sub.length; j += 1) {
        flat.push(sub[j]);
      }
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

function renderComponentFiber(root, fiber, element, ctxMap, pendingEffects) {
  const fn = element.type;
  const props = element.props ?? {};

  let hookIdx = 0;
  let memoCacheIdx = 0;
  let idSeq = 0;

  const prevDispatcher = activeDispatcher;
  activeDispatcher = {
    useState(initial) {
      const idx = hookIdx++;
      if (idx >= fiber.hooks.length) {
        const val = typeof initial === "function" ? initial() : initial;
        const hook = { kind: "state", value: val, setter: null };
        hook.setter = (nextOrUpdater) => {
          if (fiber.unmounted) {
            return;
          }
          const prev = hook.value;
          const next = typeof nextOrUpdater === "function" ? nextOrUpdater(prev) : nextOrUpdater;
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
        const hook = { kind: "memo", value: factory(), deps };
        fiber.hooks.push(hook);
        return hook.value;
      }
      const hook = fiber.hooks[idx];
      if (deps === undefined || !depsEqual(hook.deps, deps)) {
        hook.value = factory();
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
      const shouldRun = !hook.mounted || deps === undefined || !depsEqual(hook.deps, deps);
      if (shouldRun) {
        pendingEffects.push({ hook, effect, deps });
      }
    },

    useLayoutEffect(effect, deps) {
      const idx = hookIdx++;
      if (idx >= fiber.hooks.length) {
        const hook = { kind: "effect", deps: undefined, cleanup: null, mounted: false };
        fiber.hooks.push(hook);
      }
      const hook = fiber.hooks[idx];
      const shouldRun = !hook.mounted || deps === undefined || !depsEqual(hook.deps, deps);
      if (shouldRun) {
        pendingEffects.push({ hook, effect, deps });
      }
    },

    useId() {
      const seq = idSeq++;
      return `:r${fiber.path.replace(/[^a-zA-Z0-9]/g, "_")}_${seq}:`;
    },

    useContext(ctx) {
      return ctxMap.has(ctx) ? ctxMap.get(ctx) : ctx._defaultValue;
    },

    useMemoCache(size) {
      const idx = memoCacheIdx++;
      if (idx >= fiber.memoCaches.length || fiber.memoCaches[idx] === undefined) {
        const slots = new Array(size);
        for (let i = 0; i < size; i += 1) {
          slots[i] = MEMO_CACHE_SENTINEL;
        }
        fiber.memoCaches[idx] = slots;
        return slots;
      }
      return fiber.memoCaches[idx];
    },
  };

  try {
    const rendered = fn(props);
    fiber.props = props;
    return rendered;
  } finally {
    activeDispatcher = prevDispatcher;
  }
}

function reconcileChildList(root, parentFiber, rawChildren, ctxMap, pendingEffects) {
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
      domNodes.push({ kind: "text", text: String(item) });
      continue;
    }
    const slotKey = item.key !== null ? `k:${item.key}` : `i:${i}`;
    const existing = oldBySlot.get(slotKey);
    const childPath = `${parentFiber.path}/${slotKey}`;

    let fiber;
    if (existing && existing.type === item.type) {
      fiber = existing;
      usedOld.add(existing);
    } else {
      fiber = makeFiber(item.type, item.key, childPath);
    }

    const childDom = reconcileElement(root, fiber, item, ctxMap, pendingEffects);
    nextChildren.push(fiber);
    for (let j = 0; j < childDom.length; j += 1) {
      domNodes.push(childDom[j]);
    }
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

function reconcileElement(root, fiber, element, ctxMap, pendingEffects) {
  const { type, props = {} } = element;

  if (type === Fragment || type === StrictMode) {
    fiber.props = props;
    return reconcileChildList(root, fiber, props.children, ctxMap, pendingEffects);
  }

  if (type && typeof type === "object" && type.$$typeof === CONTEXT_TYPE) {
    const nextCtx = new Map(ctxMap);
    nextCtx.set(type, props.value);
    fiber.props = props;
    return reconcileChildList(root, fiber, props.children, nextCtx, pendingEffects);
  }

  if (typeof type === "function") {
    const rendered = renderComponentFiber(root, fiber, element, ctxMap, pendingEffects);
    return reconcileChildList(root, fiber, rendered, ctxMap, pendingEffects);
  }

  if (typeof type === "string") {
    fiber.props = props;
    const childDom = reconcileChildList(root, fiber, props.children, ctxMap, pendingEffects);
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
  const domNodes = reconcileChildList(root, root.rootFiber, element, new Map(), pendingEffects);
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
    if (type === Fragment || type === StrictMode) {
      return renderSubtree(props.children);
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
        useEffect() {},
        useLayoutEffect() {},
        useId() {
          return `:R${idSeq++}:`;
        },
        useContext(ctx) {
          return ctxStack.has(ctx) ? ctxStack.get(ctx) : ctx._defaultValue;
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
        const rendered = type(props);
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
  createElement,
  createContext,
  useState,
  useEffect,
  useLayoutEffect,
  useMemo,
  useCallback,
  useRef,
  useId,
  useContext,
};
