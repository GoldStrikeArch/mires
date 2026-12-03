import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const modulePath = process.argv[2];
if (!modulePath) {
  throw new Error("usage: harness.mjs <path-to-esm-bundle.mjs>");
}

const mod = await import(pathToFileURL(path.resolve(modulePath)).href);

// 1. Verify full 5-query analytical benchmark suite (240 rows, >200 rows marshaled across FFI)
const suite = mod.runBenchmarkSuite();
assert.equal(suite.rowCount, 240);
assert.equal(suite.queryDigests.length, 5);
assert.ok(suite.wideScanRows.length > 200, `expected >200 scan rows, got ${suite.wideScanRows.length}`);
assert.match(suite.masterDigest, /^[0-9a-f]{16}$/);

// Verify bit-exact parity with native Rust digest when provided
if (process.env.EXPECTED_DIGEST) {
  assert.equal(
    suite.masterDigest,
    process.env.EXPECTED_DIGEST,
    `sql-notebook digest mismatch: js=${suite.masterDigest} vs native=${process.env.EXPECTED_DIGEST}`
  );
}

// 2. Interactive SQL query + CSV ingestion + tagged enum rows + JSON/chrono summary
const csv = mod.generateSampleCsv(240);
const res = mod.runSqlQuery(
  csv,
  "SELECT region, COUNT(*) AS cnt, SUM(amount) AS gross, MIN(amount) AS lo, MAX(amount) AS hi " +
    "FROM orders WHERE refunded = false GROUP BY region ORDER BY gross DESC LIMIT 4"
);
assert.deepEqual(res.columns, ["region", "cnt", "gross", "lo", "hi"]);
assert.equal(res.rows.length, 4);
assert.equal(res.ast.statementKind, "Query");
assert.equal(res.ast.tableName, "orders");
assert.equal(res.ast.hasWhere, true);
assert.equal(res.ast.hasAggregates, true);
assert.equal(res.ast.limit, 4);
assert.equal(res.rows[0][0].kind, "Text");
assert.equal(res.rows[0][1].kind, "Int");
assert.equal(res.rows[0][2].kind, "Decimal");
assert.ok(
  res.summary.latestAmpm.includes("AM") || res.summary.latestAmpm.includes("PM"),
  `expected chrono %r AM/PM, got ${res.summary.latestAmpm}`
);
const parsedJson = JSON.parse(res.jsonReport);
assert.equal(parsedJson.rows.length, 4);

// 3. Error boundary checks (invalid SQL & unknown table throw JS Error cleanly)
assert.throws(() => mod.runSqlQuery(csv, "SELECT * FROM nonexistent"), /unknown table/);
assert.throws(() => mod.runSqlQuery(csv, "DELETE FROM orders"), /unsupported SQL statement/);

// 4. Optional .d.mts + package.json verification when built with --npm
if (process.env.CHECK_NPM_DIR) {
  const dir = process.env.CHECK_NPM_DIR;
  const pkgPath = path.join(dir, "package.json");
  assert.ok(fs.existsSync(pkgPath), `missing package.json in ${dir}`);
  const pkg = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
  assert.equal(pkg.type, "module");
  const dtsFiles = fs.readdirSync(dir).filter((f) => f.endsWith(".d.mts") || f.endsWith(".d.ts"));
  assert.ok(dtsFiles.length > 0, `expected .d.mts/.d.ts in ${dir}`);
  const dts = fs.readFileSync(path.join(dir, dtsFiles[0]), "utf8");
  assert.ok(dts.includes("runSqlQuery"), "runSqlQuery missing from .d.mts");
  assert.ok(dts.includes("runBenchmarkSuite"), "runBenchmarkSuite missing from .d.mts");
}

console.log(`SQL_NOTEBOOK_OK digest=${suite.masterDigest} scanRows=${suite.wideScanRows.length}`);
