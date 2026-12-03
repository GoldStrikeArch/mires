import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

const modulePath = process.argv[2];
if (!modulePath) {
  throw new Error("usage: harness.mjs <path-to-esm-bundle.mjs>");
}

const mod = await import(pathToFileURL(path.resolve(modulePath)).href);

// 1. Run full 320-shape geometry, tessellation, and R-tree benchmark
const report = mod.runVectorBenchmark(320);
assert.equal(report.shapeCount, 320);
assert.ok(report.fillVertexCount > 3000, `verts=${report.fillVertexCount}`);
assert.ok(report.fillIndexCount > 6000, `indices=${report.fillIndexCount}`);
assert.ok(report.strokeVertexCount > 1000);
assert.ok(report.viewportHitTotal > 100);
assert.equal(report.knnQueryTotal, 128);
assert.equal(report.sampleFillVertices.length, 512);
assert.equal(report.sampleFillIndices.length, 768);
assert.match(report.masterDigest, /^[0-9a-f]{16}$/);

if (process.env.EXPECTED_DIGEST) {
  assert.equal(
    report.masterDigest,
    process.env.EXPECTED_DIGEST,
    `vector-workbench digest mismatch: js=${report.masterDigest} vs native=${process.env.EXPECTED_DIGEST}`
  );
}

// 2. Interactive R-tree viewport hit-testing & kNN queries
const hits = mod.queryViewportHits(320, 0, 0, 500, 500);
assert.ok(Array.isArray(hits) && hits.length >= 10);
const knn = mod.queryKnnShapes(320, 250, 250, 5);
assert.equal(knn.length, 5);
for (let i = 1; i < knn.length; i++) {
  assert.ok(knn[i - 1].distMillis <= knn[i].distMillis);
}

// 3. Bulk JsUint8Array binary FFI round-trip + tamper detection
const packedU8 = mod.exportPackedMeshUint8(320);
assert.ok(packedU8 instanceof Uint8Array, "expected real JS Uint8Array from JsUint8Array");
assert.ok(packedU8.byteLength > 28);

const header = mod.inspectPackedMeshUint8(packedU8);
assert.equal(header.magic, "VW2D");
assert.equal(header.version, 1);
assert.equal(header.shapeCount, 320);
assert.equal(header.payloadChecksum, report.packedBytesChecksum);

const tampered = new Uint8Array(packedU8);
tampered[tampered.length - 1] ^= 0xff;
assert.throws(() => mod.inspectPackedMeshUint8(tampered), /checksum mismatch/);

console.log(
  `VECTOR_WORKBENCH_OK digest=${report.masterDigest} fillVerts=${report.fillVertexCount} u8Bytes=${packedU8.byteLength}`
);
