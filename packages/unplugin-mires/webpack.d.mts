import type { MiresBuildSession, MiresBundlerOptions } from "./core.mjs";

export type {
  MiresBuildProfile,
  MiresBundlerOptions,
  MiresDiscoverChunksMode,
  MiresEcmaTarget,
  MiresPanicFmt,
  MiresPanicMode,
  MiresRuntimeMode,
  MiresUseClientMode,
} from "./core.mjs";

export interface MiresWebpackResolveData {
  request: string;
  context?: string;
  readonly contextInfo?: {
    readonly issuer?: string;
  };
  readonly createData?: {
    readonly resource?: string;
    loaders?: unknown[];
  };
}

export interface MiresWebpackCompilation {
  readonly errors?: Error[];
  readonly fileDependencies?: { add(path: string): unknown };
  readonly contextDependencies?: { add(path: string): unknown };
  readonly hooks?: {
    readonly seal?: {
      tap(name: string, fn: () => void): void;
    };
  };
}

export interface MiresWebpackCompiler {
  readonly context?: string;
  readonly watchMode?: boolean;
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
    readonly thisCompilation?: {
      tap(name: string, fn: (compilation: MiresWebpackCompilation) => void): void;
    };
    readonly watchClose?: {
      tap(name: string, fn: () => void): void;
    };
    readonly shutdown?: {
      tap(name: string, fn: () => void): void;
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
            readonly afterResolve?: {
              tap(
                name: string,
                fn: (resolveData: MiresWebpackResolveData) => void
              ): void;
            };
          };
        }) => void
      ): void;
    };
  };
}

export const WEBPACK_LOADER_PATH: string;

export declare class MiresWebpackPlugin {
  readonly options: MiresBundlerOptions;
  readonly session: MiresBuildSession;
  constructor(options?: MiresBundlerOptions, sharedSession?: MiresBuildSession | null);
  apply(compiler: MiresWebpackCompiler): void;
}

export function miresWebpackPlugin(options?: MiresBundlerOptions): MiresWebpackPlugin;
export default miresWebpackPlugin;
