import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const modulePath = process.argv[2];
if (!modulePath) {
  throw new Error("usage: harness.mjs <path-to-esm-bundle.mjs>");
}

const mod = await import(pathToFileURL(path.resolve(modulePath)).href);

// 1. Deterministic 24-entry cryptographic test-vector suite (Ed25519 + ChaCha20-Poly1305 + HKDF + HMAC + postcard + zeroize)
const report = mod.runDeterministicVaultSuite();
assert.equal(report.entryCount, 24);
assert.equal(report.largestSecretBytes, 4096);
assert.equal(report.tamperChecksPassed, 5);
assert.equal(report.zeroizeVerified, true);
assert.match(report.masterSha256, /^[0-9a-f]{64}$/);
assert.ok(report.sampleEnvelope instanceof Uint8Array && report.sampleEnvelope.length > 128);

if (process.env.EXPECTED_DIGEST) {
  assert.equal(
    report.masterSha256,
    process.env.EXPECTED_DIGEST,
    `crypto-vault SHA-256 mismatch: js=${report.masterSha256} vs native=${process.env.EXPECTED_DIGEST}`
  );
}

// Reopen sample Vec<u8> envelope across FFI
const reopened = mod.openEntry(
  "mires-phase-4c-deterministic-master-key-2026!",
  report.sampleEnvelope
);
assert.deepEqual(reopened, report.sampleOpened);

// 2. Live WebCrypto CSPRNG mode (getrandom + mires::random >65KB chunking + uuid v4)
const entropy = mod.verifyCsprngEntropy();
assert.equal(entropy.getrandomDistinct, true);
assert.equal(entropy.miresRandomDistinct, true);
assert.equal(entropy.largeChunkLen, 70000);
assert.ok(entropy.largeHeadNonzero > 60000);
assert.ok(entropy.largeTailNonzero > 4000);
assert.equal(entropy.uuidsDistinct, true);

const live1 = mod.sealEntryLive("vault-pass-🔐", "DB Prod", "admin", "super-secret-value");
const live2 = mod.sealEntryLive("vault-pass-🔐", "DB Prod", "admin", "super-secret-value");
assert.notEqual(live1.entryId, live2.entryId);
assert.notEqual(mod.sha256Bytes(live1.wireBytes), mod.sha256Bytes(live2.wireBytes));
const openedLive = mod.openEntry("vault-pass-🔐", live1.wireBytes);
assert.equal(openedLive.label, "DB Prod");
assert.equal(openedLive.secretPreview, "super-secret-value");

// 3. Bulk JsUint8Array binary envelope FFI + tamper rejection
const u8Env = mod.sealEntryLiveUint8("u8-pass", "SigningKey", "ops", "top-secret-42");
assert.ok(u8Env instanceof Uint8Array, "expected real JS Uint8Array from sealEntryLiveUint8");
const openedU8 = mod.openEntryUint8("u8-pass", u8Env);
assert.equal(openedU8.label, "SigningKey");
assert.equal(openedU8.secretPreview, "top-secret-42");

assert.throws(() => mod.openEntryUint8("wrong-pass", u8Env), /mismatch|failed/i);
const corrupted = new Uint8Array(u8Env);
corrupted[corrupted.length - 10] ^= 0x01;
assert.throws(() => mod.openEntryUint8("u8-pass", corrupted), /failed|mismatch|decode/i);

// 4. Optional --npm + .d.mts verification
if (process.env.CHECK_NPM_DIR) {
  const dir = process.env.CHECK_NPM_DIR;
  const pkgPath = path.join(dir, "package.json");
  assert.ok(fs.existsSync(pkgPath), `missing package.json in ${dir}`);
  const dtsFiles = fs.readdirSync(dir).filter((f) => f.endsWith(".d.mts") || f.endsWith(".d.ts"));
  assert.ok(dtsFiles.length > 0, `expected .d.mts/.d.ts in ${dir}`);
  const dts = fs.readFileSync(path.join(dir, dtsFiles[0]), "utf8");
  assert.ok(dts.includes("runDeterministicVaultSuite"), "missing runDeterministicVaultSuite in .d.mts");
  assert.ok(dts.includes("sealEntryLive"), "missing sealEntryLive in .d.mts");
}

console.log(
  `CRYPTO_VAULT_OK sha256=${report.masterSha256.slice(0, 16)}... wireBytes=${report.totalWireBytes} u8Bytes=${u8Env.byteLength}`
);
