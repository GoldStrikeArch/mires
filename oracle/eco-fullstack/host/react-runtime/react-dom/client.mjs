import { __batched, __commitRoot, __unmountRoot } from "../react/index.mjs";

export function createRoot(container) {
  if (!container || typeof container !== "object") {
    throw new TypeError("createRoot expects a DOM container object");
  }
  if (!Array.isArray(container.children)) {
    container.children = [];
  }
  container.__miresBatch = __batched;

  const root = {
    container,
    rootFiber: null,
    lastElement: null,
    unmounted: false,

    __renderNow() {
      if (this.unmounted || this.lastElement === null) {
        return;
      }
      __commitRoot(this, this.lastElement);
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
      __unmountRoot(this);
    },
  };

  return root;
}

export function hydrateRoot(container, element) {
  const root = createRoot(container);
  root.render(element);
  return root;
}

export default { createRoot, hydrateRoot };
