export const DEFAULT_BUCKET = "prod-telemetry";

export function formatBadge(prefix, ...parts) {
  return `${prefix}[${parts.join("/")}]`;
}

export class MetricsRecorder {
  constructor(host, options) {
    this._host = host;
    this.name = options.name;
    this._namespace = options.namespace ?? "default";
    this._bucket = options.bucket ?? DEFAULT_BUCKET;
    this._strict = Boolean(options.strict);
    this._onSample = typeof options.onSample === "function" ? options.onSample : null;
    this._tags = [];
    this._values = [];
  }

  get count() {
    return this._values.length;
  }

  record(label, value) {
    const tag = `${this._namespace}:${this._bucket}:${label}`;
    this._tags.push(tag);
    this._values.push(value);
    if (this._host && typeof this._host.setAttribute === "function") {
      this._host.setAttribute("data-last-metric", `${label}=${value}`);
    }
    if (this._onSample !== null) {
      this._onSample(value);
    }
    return this._values.length;
  }

  findTag(idx) {
    return idx >= 0 && idx < this._tags.length ? this._tags[idx] : null;
  }

  static version() {
    return "2.4.0-kit";
  }
}
