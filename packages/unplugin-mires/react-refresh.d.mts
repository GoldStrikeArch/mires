/**
 * React Fast Refresh HMR activation mode.
 */
export type MiresReactRefreshMode = "auto" | boolean;

/**
 * Top-level PascalCase React component export detected by {@link extractReactComponentExports}.
 */
export interface MiresReactComponentExport {
  readonly localName: string;
  readonly exportName: string;
  readonly from?: string;
}

/**
 * Options accepted by {@link wrapWithReactRefresh}.
 */
export interface MiresReactRefreshWrapOptions {
  /** Module specifier for the React Fast Refresh runtime (defaults to `"/@react-refresh"`). */
  refreshRuntimeId?: string;
  /** Optional pre-extracted component bindings. */
  components?: readonly MiresReactComponentExport[];
  /** Optional pre-extracted zero-arg `#[component]` factory names. */
  componentFactories?: readonly string[];
}

/**
 * Result of inspecting an emitted ESM module for React Fast Refresh targets.
 */
export interface MiresReactRefreshTargets {
  readonly components: MiresReactComponentExport[];
  readonly componentFactories: string[];
  readonly hasTargets: boolean;
}

export const DEFAULT_REFRESH_RUNTIME_ID: "/@react-refresh";
export const REACT_JSX_RUNTIMES: Set<string>;

export function normalizeReactRefreshOption(raw?: MiresReactRefreshMode, label?: string): MiresReactRefreshMode;
export function normalizeRefreshRuntimeId(raw?: string, label?: string): string;
export function extractReactComponentExports(code: string): MiresReactComponentExport[];
export function extractMiresComponentFactories(code: string): string[];
export function inspectReactRefreshTargets(code: string): MiresReactRefreshTargets;
export function extractMiresHookSignatures(code: string): Map<string, string>;
export function wrapWithReactRefresh(
  code: string,
  moduleId: string,
  options?: MiresReactRefreshWrapOptions
): string;
export function buildReactRefreshPreambleScript(refreshRuntimeId: string): string;
