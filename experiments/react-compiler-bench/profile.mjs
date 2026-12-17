import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const dist = resolve(import.meta.dirname, "dist");
const report = JSON.parse(readFileSync(resolve(dist, "results.json"), "utf8"));
for (const { file, sha256 } of report.sizes) {
  if (!file || createHash("sha256").update(readFileSync(resolve(dist, file))).digest("hex") !== sha256) {
    throw Error("Benchmarked modules have changed. Run npm run bench first.");
  }
}

console.log(`Node ${report.node}, React ${report.react} (${report.mode}), whole modules in bytes`);
console.table(report.sizes.map(({ id, rawB, minB, gzRawB, gzMinB }) => ({ id, rawB, minB, gzRawB, gzMinB })));
for (const { name, samples, ms, kind } of report.benchmarks) {
  if (kind !== "ssr") continue;
  console.log(`${name}, ms/render`);
  console.table(Object.entries(samples).map(([id, values]) => ({
    id, rounds: values.length, min: Math.min(...values), median: ms[id], max: Math.max(...values),
  })));
}
