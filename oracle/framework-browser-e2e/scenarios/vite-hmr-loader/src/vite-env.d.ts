/// <reference types="vite/client" />

declare module "/@react-refresh" {
  const runtime: {
    performReactRefresh?: () => void;
    enqueueUpdate?: () => void;
  };
  export default runtime;
  export function performReactRefresh(): void;
  export function enqueueUpdate(): void;
}
