import type { MiresBundlerOptions } from "./core.mjs";

export type { MiresBundlerOptions } from "./core.mjs";

export interface MiresBunOnResolveArgs {
  readonly path: string;
  readonly importer: string;
  readonly namespace?: string;
}

export interface MiresBunPluginBuilder {
  onStart?(callback: () => void | Promise<void>): void;
  onResolve(
    options: { filter: RegExp; namespace?: string },
    callback: (
      args: MiresBunOnResolveArgs
    ) => { path: string; namespace?: string } | undefined | Promise<{ path: string; namespace?: string } | undefined>
  ): void;
}

export interface MiresBunPlugin {
  readonly name: "bun-plugin-mires";
  setup(build: MiresBunPluginBuilder): void;
}

/**
 * Creates a Bun plugin compatible with both `Bun.build` and `Bun.plugin` runtime preloading.
 */
export function miresBunPlugin(options?: MiresBundlerOptions): MiresBunPlugin;
export default miresBunPlugin;
