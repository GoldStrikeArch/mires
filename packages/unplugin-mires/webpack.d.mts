import type { MiresBuildSession, MiresBundlerOptions } from "./core.mjs";

export type { MiresBundlerOptions } from "./core.mjs";

export interface MiresWebpackResolveData {
  request: string;
  context?: string;
}

export interface MiresWebpackCompilation {
  readonly fileDependencies?: { add(path: string): unknown };
  readonly contextDependencies?: { add(path: string): unknown };
}

export interface MiresWebpackCompiler {
  readonly context?: string;
  readonly options?: {
    readonly mode?: "development" | "production" | "none";
  };
  readonly modifiedFiles?: ReadonlySet<string>;
  readonly removedFiles?: ReadonlySet<string>;
  readonly hooks: {
    readonly beforeCompile?: {
      tapPromise(name: string, fn: () => Promise<void>): void;
    };
    readonly watchRun?: {
      tapPromise(name: string, fn: (compiler: MiresWebpackCompiler) => Promise<void>): void;
    };
    readonly afterCompile?: {
      tap(name: string, fn: (compilation: MiresWebpackCompilation) => void): void;
    };
    readonly normalModuleFactory?: {
      tap(
        name: string,
        fn: (nmf: {
          readonly hooks?: {
            readonly beforeResolve?: {
              tapPromise(
                name: string,
                fn: (resolveData: MiresWebpackResolveData) => Promise<void>
              ): void;
            };
          };
        }) => void
      ): void;
    };
  };
}

export declare class MiresWebpackPlugin {
  readonly options: MiresBundlerOptions;
  readonly session: MiresBuildSession;
  constructor(options?: MiresBundlerOptions, sharedSession?: MiresBuildSession | null);
  apply(compiler: MiresWebpackCompiler): void;
}

export function miresWebpackPlugin(options?: MiresBundlerOptions): MiresWebpackPlugin;
export default miresWebpackPlugin;
