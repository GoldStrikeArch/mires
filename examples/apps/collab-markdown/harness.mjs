import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const modulePath = process.argv[2];
if (!modulePath) {
  throw new Error("usage: harness.mjs <path-to-esm-bundle.mjs>");
}

const mod = await import(pathToFileURL(path.resolve(modulePath)).href);

// 1. Run deterministic 120-edit collaborative stress suite
const report = mod.runCollabStress();
assert.equal(report.editCount, 120);
assert.equal(report.revisionCount, 13);
assert.equal(report.snapshotIsolationVerified, true);
assert.ok(report.finalUtf16Len > report.finalChars, "expected emoji surrogate pairs");
assert.ok(report.finalBytes > report.finalUtf16Len, "expected multi-byte UTF-8");
assert.ok(report.layoutBoxCount > 40, `expected >40 layout boxes, got ${report.layoutBoxCount}`);
assert.match(report.masterDigest, /^[0-9a-f]{16}$/);

if (process.env.EXPECTED_DIGEST) {
  assert.equal(
    report.masterDigest,
    process.env.EXPECTED_DIGEST,
    `collab-markdown digest mismatch: js=${report.masterDigest} vs native=${process.env.EXPECTED_DIGEST}`
  );
}

// 2. Exercise interactive ES6 class (`CollabStudio`) handle + methods across JS boundary
const studio = new mod.CollabStudio("InteractiveDoc", "# Hello 🚀\n\nBody text.\n");
try {
  assert.equal(studio.title(), "InteractiveDoc");
  assert.equal(studio.revisionCount(), 1);
  const c0 = studio.insertUtf16(10, " 世界");
  assert.equal(c0.line, 0);
  assert.equal(c0.utf16Col, 13);
  const rev1 = studio.snapshot("added-cjk");
  assert.equal(rev1, 1);

  studio.insertUtf16(studio.currentText().length, "\n## Metrics\n\n| K | V |\n| - | - |\n| a | 1 |\n");
  const rev2 = studio.snapshot("added-table");
  assert.equal(rev2, 2);

  // CoW snapshot 0 must stay untouched
  assert.equal(studio.revisionText(0), "# Hello 🚀\n\nBody text.\n");

  const diff = studio.diffRevisions(0, 2);
  assert.ok(diff.linesAdded >= 5);
  assert.ok(diff.wordsAdded >= 3);

  const rendered = studio.renderMarkdown();
  assert.equal(rendered.tables, 1);
  assert.equal(rendered.headings.length, 2);
  assert.ok(rendered.html.includes("<table>"));

  const desktop = studio.computeLayout(1440, 900);
  const mobile = studio.computeLayout(390, 844);
  assert.equal(desktop.breakpoint, "desktop");
  assert.equal(mobile.breakpoint, "mobile");
  assert.equal(desktop.boxes.find((b) => b.id === "sidebar").widthTenths, 2400);
  assert.equal(mobile.boxes.find((b) => b.id === "sidebar").widthTenths, 0);

  const digest = studio.stateDigest(1440, 900);
  assert.match(digest, /^[0-9a-f]{16}$/);

  assert.throws(() => studio.revisionText(99), /unknown revision/);
} finally {
  if (typeof studio.free === "function") {
    studio.free();
  }
}

console.log(`COLLAB_MARKDOWN_OK digest=${report.masterDigest} boxes=${report.layoutBoxCount}`);
