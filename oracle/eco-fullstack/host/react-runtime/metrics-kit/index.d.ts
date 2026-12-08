/** Shared base options for metrics widgets. */
export interface BaseMetricsOptions {
  /** Optional namespace identifier. */
  namespace?: string;
}

/** Configuration passed when constructing a MetricsRecorder. */
export interface MetricsOptions extends BaseMetricsOptions {
  /** Human-readable recorder name. */
  name: string;
  /** Metric bucket key. */
  bucket?: string;
  /** Whether strict sample validation is enabled. */
  strict?: boolean;
  /** Invoked whenever a numeric sample is recorded. */
  onSample?: (val: number) => void;
}

/** Host-side metrics recorder attached to a DOM host element. */
export declare class MetricsRecorder {
  constructor(host: HTMLElement, options: MetricsOptions);
  /** Read-only recorder name. */
  readonly name: string;
  /** Number of recorded samples. */
  get count(): number;
  /** Records a labeled numeric sample and returns the updated sample count. */
  record(label: string, value: number): number;
  /** Looks up a recorded tag by index, returning null if out of bounds. */
  findTag(idx: number): string | null;
  /** Returns the metrics-kit library version string. */
  static version(): string;
}

/** Formats a metrics badge string from variadic parts. */
export declare function formatBadge(prefix: string, ...parts: string[]): string;

/** Default built-in metrics bucket name. */
export declare const DEFAULT_BUCKET: string;
