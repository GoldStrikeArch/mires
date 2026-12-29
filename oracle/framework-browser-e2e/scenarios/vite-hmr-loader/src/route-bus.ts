export type LoaderFn = () => string;

let activeLoader: LoaderFn | null = null;
const listeners = new Set<() => void>();

export function registerRouteLoader(fn: LoaderFn): void {
  activeLoader = fn;
}

export function runActiveLoader(): string {
  if (!activeLoader) {
    throw new Error("route loader not registered");
  }
  return activeLoader();
}

export function notifyRouteLoaderUpdated(nextLoader: LoaderFn): void {
  activeLoader = nextLoader;
  for (const listener of listeners) {
    listener();
  }
}

export function subscribeRouteLoader(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
