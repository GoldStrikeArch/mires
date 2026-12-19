#!/usr/bin/env node
// Multi-engine JS <-> Rust FFI test harness.
// Runs identically under Node (V8), Bun (JavaScriptCore), and Deno (V8).
//
// Usage:
//   <engine> oracle/js-ffi/harness/run-engine.mjs <coreDir> <chunksDir> <npmConsumerDir>

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

const [coreDir, chunksDir, npmConsumerDir] = process.argv.slice(2);
if (!coreDir || !chunksDir || !npmConsumerDir) {
  console.error("Usage: run-engine.mjs <coreDir> <chunksDir> <npmConsumerDir>");
  process.exit(2);
}

function detectEngine() {
  if (typeof globalThis.Deno !== "undefined") {
    return { name: "deno", version: globalThis.Deno.version.deno };
  }
  if (typeof globalThis.Bun !== "undefined") {
    return { name: "bun", version: globalThis.Bun.version };
  }
  return { name: "node", version: process.version };
}

function f32Tag(x) {
  if (Number.isNaN(x)) return "NaN";
  if (x === Infinity) return "Infinity";
  if (x === -Infinity) return "-Infinity";
  if (Object.is(x, -0)) return "-0";
  const dv = new DataView(new ArrayBuffer(4));
  dv.setFloat32(0, x, false);
  return dv.getUint32(0, false).toString(16).padStart(8, "0");
}

function f64Tag(x) {
  if (Number.isNaN(x)) return "NaN";
  if (x === Infinity) return "Infinity";
  if (x === -Infinity) return "-Infinity";
  if (Object.is(x, -0)) return "-0";
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, x, false);
  return dv.getBigUint64(0, false).toString(16).padStart(16, "0");
}

function normalizeAddress(a) {
  return {
    country: a.country,
    postalCode: a.postalCode === undefined ? null : a.postalCode,
    streetName: a.streetName,
  };
}

function normalizeUser(u) {
  return {
    backupAddress: u.backupAddress === undefined ? null : normalizeAddress(u.backupAddress),
    displayName: u.displayName,
    homeAddress: normalizeAddress(u.homeAddress),
    priority: u.priority,
    scoreResult:
      u.scoreResult.TAG === "Ok"
        ? { TAG: "Ok", _0: u.scoreResult._0 }
        : { TAG: "Err", _0: u.scoreResult._0 },
    tags: [...u.tags],
    type: u.type,
    userId: u.userId,
  };
}

function normalizeAction(a) {
  switch (a.TAG) {
    case "Idle":
      return { TAG: "Idle" };
    case "TagCode":
      return { TAG: "TagCode", _0: a._0 };
    case "RenameField":
      return {
        TAG: "RenameField",
        key: a.key,
        newName: a.newName,
        note: a.note === undefined ? null : a.note,
        oldName: a.oldName,
      };
    case "Nested":
      return { TAG: "Nested", _0: normalizeUser(a._0) };
    default:
      throw new Error(`Unexpected WorkflowAction TAG: ${JSON.stringify(a)}`);
  }
}

function normalizeExprTree(e) {
  switch (e.TAG) {
    case "Lit":
      return { TAG: "Lit", _0: e._0 };
    case "Var":
      return { TAG: "Var", _0: e._0 };
    case "Neg":
      return { TAG: "Neg", _0: normalizeExprTree(e._0) };
    case "Add":
      return { TAG: "Add", _0: normalizeExprTree(e._0), _1: normalizeExprTree(e._1) };
    case "Let":
      return {
        TAG: "Let",
        body: normalizeExprTree(e.body),
        name: e.name,
        val: normalizeExprTree(e.val),
      };
    default:
      throw new Error(`Unexpected ExprTree TAG: ${JSON.stringify(e)}`);
  }
}

function normalizeTreeNode(n) {
  return {
    children: n.children.map(normalizeTreeNode),
    label: n.label,
    next: n.next === undefined ? null : normalizeTreeNode(n.next),
  };
}

function cmpCodePoints(a, b) {
  const ca = Array.from(a, (ch) => ch.codePointAt(0));
  const cb = Array.from(b, (ch) => ch.codePointAt(0));
  const len = Math.min(ca.length, cb.length);
  for (let i = 0; i < len; i++) {
    if (ca[i] !== cb[i]) return ca[i] - cb[i];
  }
  return ca.length - cb.length;
}

function sampleUser(okScore) {
  return {
    userId: 41,
    displayName: "Ada Lovelace",
    type: "admin",
    priority: "High",
    homeAddress: {
      streetName: "10 Downing",
      postalCode: "SW1A",
      country: "gb",
    },
    ...(okScore
      ? {
          backupAddress: {
            streetName: "42 Baker",
            country: "uk",
          },
        }
      : {}),
    tags: ["math", "rust"],
    scoreResult: okScore ? { TAG: "Ok", _0: 90 } : { TAG: "Err", _0: "stale" },
  };
}

const cases = [];
async function runCase(id, category, fn) {
  try {
    const detail = await fn();
    cases.push({ id, category, ok: true, detail: detail ?? null });
    return detail;
  } catch (err) {
    cases.push({
      id,
      category,
      ok: false,
      error: err instanceof Error ? `${err.message}\n${err.stack ?? ""}` : String(err),
    });
    return null;
  }
}

const core = await import(pathToFileURL(path.join(coreDir, "ffi_core.mjs")).href);
const alpha = await import(pathToFileURL(path.join(chunksDir, "alpha.mjs")).href);
const beta = await import(pathToFileURL(path.join(chunksDir, "beta.mjs")).href);
const counterWidget = await import(pathToFileURL(path.join(chunksDir, "counter_widget.mjs")).href);
const workerRpc = await import(pathToFileURL(path.join(chunksDir, "worker_rpc.mjs")).href);

const parityDigest = {};
const runtimeDigest = {};
const knownBugs = {};

// ---------------------------------------------------------------------------
// 1. Structs, Enums, Renaming, Option, Result, Raw Exports
// ---------------------------------------------------------------------------
await runCase("structs_roundtrip", "structs_enums", () => {
  const okUser = core.roundtripUser(sampleUser(true));
  const errUser = core.roundtripUser(sampleUser(false));
  assert.equal(okUser.userId, 42);
  assert.equal(okUser.type, "admin");
  assert.equal(okUser.priority, "Critical");
  assert.equal(okUser.backupAddress?.streetName, "alt:42 Baker");
  assert.equal(errUser.backupAddress, undefined);
  assert.deepEqual(errUser.scoreResult, { TAG: "Err", _0: "err:stale" });
  parityDigest.structs_roundtrip = {
    okUser: normalizeUser(okUser),
    errUser: normalizeUser(errUser),
  };
});

await runCase("enums_actions", "structs_enums", () => {
  const r1 = core.processAction({ TAG: "Idle" }, 2);
  const r2 = core.processAction({ TAG: "TagCode", _0: 17 }, 3);
  const r3 = core.processAction(
    { TAG: "RenameField", oldName: "legacy", newName: "modern", key: "primary_key" },
    4,
  );
  const r4 = core.processAction({ TAG: "Nested", _0: sampleUser(true) }, 5);
  parityDigest.enums_actions = [
    [normalizeAction(r1[0]), r1[1]],
    [normalizeAction(r2[0]), r2[1]],
    [normalizeAction(r3[0]), r3[1]],
    [normalizeAction(r4[0]), r4[1]],
  ];
});

await runCase("results_and_optionals", "structs_enums", () => {
  const divOk = core.checkedDivide(42, 6);
  let divZeroErr = null;
  try {
    core.checkedDivide(1, 0);
  } catch (e) {
    assert.ok(e instanceof Error);
    divZeroErr = e.message;
  }
  let divOverflowErr = null;
  try {
    core.checkedDivide(-2147483648, -1);
  } catch (e) {
    assert.ok(e instanceof Error);
    divOverflowErr = e.message;
  }
  const jsErrOk = core.checkedJsError("  mires  ");
  let jsErrFail = null;
  try {
    core.checkedJsError("   ");
  } catch (e) {
    assert.ok(e instanceof Error);
    jsErrFail = e.cause?.message ?? e.message;
  }
  const structErrOk = core.checkedStructuredError(200, "fine");
  let structErrFail = null;
  try {
    core.checkedStructuredError(422, "bad-field");
  } catch (e) {
    assert.ok(e instanceof Error);
    assert.ok(e.cause && typeof e.cause === "object", "structured Err must populate Error.cause");
    structErrFail = { detailMsg: e.cause.detailMsg, errorCode: e.cause.errorCode };
  }
  const opt0 = core.optionalTailEcho("a");
  const opt1 = core.optionalTailEcho("b", 7);
  const opt2 = core.optionalTailEcho("c", -3, true);
  const rawAdd = core.rawAddU32(0xffffffff, 5);
  assert.equal(rawAdd, 4);
  parityDigest.results_and_optionals = {
    divOk,
    divZeroErr,
    divOverflowErr,
    jsErrOk,
    jsErrFail,
    structErrOk,
    structErrFail,
    opt0,
    opt1,
    opt2,
    rawAdd,
  };
});

// ---------------------------------------------------------------------------
// 2. ES6 Classes, Drop, Symbol.dispose, skip, async methods
// ---------------------------------------------------------------------------
await runCase("class_ledger_parity", "classes", () => {
  core.clearDropLog();
  const l1 = new core.Ledger("alpha", 10);
  const t1 = l1.recordEntry("init", 5);
  const t2 = l1.applyWeights({ b: 3, a: -2 });
  const summary = l1.currentSummary();
  const custom = l1.customLabel();
  const finalRep = l1.intoFinalReport();

  const l2 = core.Ledger.fromSeed("beta");
  const l2Summary = l2.currentSummary();
  l2.free();
  l2.free(); // idempotent double-free must not throw or double-drop!

  const drops = core.takeDropLog();
  assert.deepEqual(drops, ["Ledger:alpha", "Ledger:beta"]);
  parityDigest.class_ledger = {
    combine: core.Ledger.combineTotals(19, 23),
    custom,
    drops,
    finalRep,
    l2Summary,
    summary,
    t1,
    t2,
  };
});

await runCase("class_lifecycle_dispose_and_async", "classes", async () => {
  core.clearDropLog();
  const l1 = new core.Ledger("consumed", 1);
  assert.equal(typeof l1.internalSecret, "undefined", "#[js_export(skip)] must hide camelCase");
  assert.equal(typeof l1.internal_secret, "undefined", "#[js_export(skip)] must hide snake_case");
  const report = l1.intoFinalReport();
  let uafConsumed = null;
  try {
    l1.currentSummary();
  } catch (e) {
    uafConsumed = e.message;
  }
  assert.match(uafConsumed ?? "", /already freed/);

  const l2 = new core.Ledger("freed", 2);
  l2.free();
  l2.free();
  let uafFreed = null;
  try {
    l2.recordEntry("x", 1);
  } catch (e) {
    uafFreed = e.message;
  }
  assert.match(uafFreed ?? "", /already freed/);

  const hasSymbolDispose = typeof Symbol.dispose !== "undefined";
  assert.equal(hasSymbolDispose, true, "Symbol.dispose expected in modern Node/Bun/Deno");
  const l3 = new core.Ledger("disposed", 3);
  l3[Symbol.dispose]();
  l3[Symbol.dispose](); // idempotent
  let uafDisposed = null;
  try {
    l3.currentSummary();
  } catch (e) {
    uafDisposed = e.message;
  }
  assert.match(uafDisposed ?? "", /already freed/);

  const banner = await core.Ledger.fetchBanner("v4");
  const l4 = new core.Ledger("async-drop", 9);
  const asyncFinal = await l4.finishAsync("done");
  let uafAsync = null;
  try {
    l4.currentSummary();
  } catch (e) {
    uafAsync = e.message;
  }
  assert.match(uafAsync ?? "", /already freed/);

  const drops = core.takeDropLog();
  assert.deepEqual(drops, [
    "Ledger:consumed",
    "Ledger:freed",
    "Ledger:disposed",
    "Ledger:async-drop",
  ]);
  runtimeDigest.class_lifecycle = {
    report,
    uafConsumed,
    uafFreed,
    uafDisposed,
    uafAsync,
    banner,
    asyncFinal,
    drops,
  };
});

// ---------------------------------------------------------------------------
// 3. Opaque Types (#[js_opaque]) & HostHandle
// ---------------------------------------------------------------------------
await runCase("opaque_handles_identity", "opaque", () => {
  const tokA = { kind: "token", id: 1 };
  const tokB = { kind: "token", id: 2 };
  const tokC = Symbol("tokC");
  const sess = { sid: "sess-42" };
  const elem = { tagName: "SECTION", attrs: { role: "main" } };

  const out = core.roundtripEnvelope({
    primaryToken: tokA,
    secondarySession: sess,
    elementRef: elem,
    extraTokens: [tokA, tokB, tokC],
  });
  assert.strictEqual(out.primaryToken, tokA);
  assert.strictEqual(out.secondarySession, sess);
  assert.strictEqual(out.elementRef, elem);
  assert.equal(out.extraTokens.length, 3);
  assert.strictEqual(out.extraTokens[0], tokC);
  assert.strictEqual(out.extraTokens[1], tokB);
  assert.strictEqual(out.extraTokens[2], tokA);

  const outNoSess = core.roundtripEnvelope({
    primaryToken: tokB,
    elementRef: elem,
    extraTokens: [],
  });
  assert.strictEqual(outNoSess.primaryToken, tokB);
  assert.strictEqual(outNoSess.secondarySession, undefined);

  core.vaultClear();
  const idx0 = core.vaultStoreToken(tokA);
  const idx1 = core.vaultStoreToken(tokB);
  assert.strictEqual(core.vaultGetToken(idx0), tokA);
  assert.strictEqual(core.vaultGetToken(idx1), tokB);
  assert.strictEqual(core.vaultGetToken(99), undefined);
  core.vaultClear();
  assert.strictEqual(core.vaultGetToken(0), undefined);

  assert.strictEqual(core.echoHostHandle(tokA), tokA);
  assert.strictEqual(core.echoJsValue(elem), elem);

  runtimeDigest.opaque_handles = {
    envelopeIdentity: true,
    vaultIdentity: true,
    hostHandleIdentity: true,
    jsValueIdentity: true,
  };
});

// ---------------------------------------------------------------------------
// 4. Typed Callbacks (JsFn) & Cross-Boundary Exception Unwinding
// ---------------------------------------------------------------------------
await runCase("js_fn_callbacks", "callbacks", () => {
  let zeroCalls = 0;
  const hookLogs = [];
  const resWithHook = core.invokeCallbacks(
    10,
    () => {
      zeroCalls += 1;
      return 5;
    },
    (x) => x * 2,
    (x, tag) => {
      hookLogs.push(`${x}:${tag}`);
      return x + tag.length;
    },
    [(x) => x + 1, (x) => x * 3],
  );
  const resNoHook = core.invokeCallbacks(4, () => 1, (x) => x + 10, undefined, []);

  let underflowErr = null;
  try {
    core.invokeCallbacks(-200000, () => 0, (x) => x, undefined, []);
  } catch (e) {
    underflowErr = e.message;
  }

  const mult7 = core.makeMultiplierFn(7);
  assert.equal(typeof mult7, "function");
  assert.equal(mult7(6), 42);
  assert.equal(mult7(-3), -21);

  const tokIn = { marker: "in" };
  const tokOut = { marker: "out" };
  let seenTok = null;
  const returnedTok = core.transformOpaqueViaCallback(tokIn, (t) => {
    seenTok = t;
    return tokOut;
  });
  assert.strictEqual(seenTok, tokIn);
  assert.strictEqual(returnedTok, tokOut);

  runtimeDigest.js_fn_callbacks = {
    zeroCalls,
    hookLogs,
    resWithHook,
    resNoHook,
    underflowErr,
    multResults: [mult7(6), mult7(-3)],
    opaqueCallbackIdentity: true,
  };
});

await runCase("unwind_js_callback_throws", "unwinding", () => {
  core.resetModuleState();
  const normal = core.runGuardedCallback((x) => x * 10);
  assert.equal(normal, 150);
  assert.deepEqual(core.takeDropLog(), ["frame-3", "frame-2", "frame-1"]);

  const results = {};
  const payloads = [
    ["error", new Error("js-callback-boom")],
    ["string", "plain-string-exception"],
    ["object", { code: 418, reason: "teapot" }],
  ];
  for (const [label, payload] of payloads) {
    core.clearDropLog();
    let caught = null;
    try {
      core.runGuardedCallback(() => {
        throw payload;
      });
    } catch (e) {
      caught = e;
    }
    const drops = core.takeDropLog();
    assert.strictEqual(caught, payload, `Exact thrown ${label} must propagate`);
    assert.deepEqual(drops, ["frame-3", "frame-2", "frame-1"], `LIFO drops for ${label}`);
    const health = core.bumpModuleState(10);
    results[label] = { exactIdentity: true, drops, health };
  }
  runtimeDigest.unwind_js_throws = { normal, results };
});

await runCase("try_call_catch_in_rust", "unwinding", () => {
  core.clearDropLog();
  const okVal = core.runTryCallback((x) => x * 4, 10);
  assert.equal(okVal, 41);
  const okDrops = core.takeDropLog();
  assert.deepEqual(okDrops, ["try-guard"]);

  const caughtKinds = {};
  for (const [label, payload] of [
    ["error", new Error("caught")],
    ["string", "str"],
    ["object", { k: 1 }],
  ]) {
    core.clearDropLog();
    let msg = null;
    try {
      core.runTryCallback(() => {
        throw payload;
      }, 1);
    } catch (e) {
      msg = e.message;
    }
    const drops = core.takeDropLog();
    assert.equal(msg, `caught-js-throw:${label}`);
    assert.deepEqual(drops, ["try-guard"]);
    caughtKinds[label] = { msg, drops };
  }
  runtimeDigest.try_call_catch = { okVal, okDrops, caughtKinds };
});

await runCase("unwind_rust_panic", "unwinding", () => {
  core.resetModuleState();
  core.clearDropLog();
  let panicMsg = null;
  let isError = false;
  try {
    core.triggerGuardedPanic("boom42");
  } catch (e) {
    isError = e instanceof Error;
    panicMsg = e instanceof Error ? e.message : String(e);
  }
  const drops = core.takeDropLog();
  assert.equal(isError, true, "Rust panic must throw JS Error");
  assert.match(panicMsg ?? "", /ffi-panic:boom42/);
  assert.deepEqual(drops, ["panic-3", "panic-2", "panic-1"]);
  const postPanicHealth = core.bumpModuleState(77);
  assert.equal(postPanicHealth, 77);
  runtimeDigest.unwind_rust_panic = { isError, panicMsg, drops, postPanicHealth };
});

// ---------------------------------------------------------------------------
// 5. Numeric, String, Collection & Edge-Case Marshal Parity
// ---------------------------------------------------------------------------
await runCase("small_ints_parity", "marshaling", () => {
  const inputs = [
    { vI8: -128, vU8: 0, vI16: -32768, vU16: 0, vI32: -2147483648, vU32: 0, ch: "\0" },
    { vI8: 127, vU8: 255, vI16: 32767, vU16: 65535, vI32: 2147483647, vU32: 4294967295, ch: "🚀" },
    { vI8: -1, vU8: 128, vI16: -1, vU16: 32768, vI32: -1, vU32: 0x80000000, ch: "Я" },
  ];
  parityDigest.small_ints = inputs.map((inp) => {
    const [echo, digest] = core.smallIntsParity(inp);
    assert.equal(typeof echo.ch, "string", "char must marshal as a 1-char JS string");
    return {
      ch: echo.ch.codePointAt(0),
      digest,
      vI16: echo.vI16,
      vI32: echo.vI32,
      vI8: echo.vI8,
      vU16: echo.vU16,
      vU32: echo.vU32,
      vU8: echo.vU8,
    };
  });
});

await runCase("big_ints_parity", "marshaling", () => {
  const inputs = [
    { vI64: 0n, vU64: 0n, vI128: 0n, vU128: 0n },
    { vI64: -1n, vU64: (1n << 53n) + 1n, vI128: -((1n << 53n) + 1n), vU128: (1n << 64n) + 1n },
    { vI64: -(1n << 63n), vU64: (1n << 64n) - 1n, vI128: -(1n << 127n), vU128: (1n << 128n) - 1n },
    { vI64: (1n << 63n) - 1n, vU64: (1n << 63n) - 1n, vI128: (1n << 127n) - 1n, vU128: (1n << 127n) - 1n },
  ];
  parityDigest.big_ints = inputs.map((inp) => {
    const [echo, digest] = core.bigIntsParity(inp);
    assert.equal(typeof echo.vI64, "bigint");
    assert.equal(typeof echo.vU64, "bigint");
    assert.equal(typeof echo.vI128, "bigint");
    assert.equal(typeof echo.vU128, "bigint");
    const arith = core.bigIntArith(inp.vI128, inp.vU128);
    return {
      arithI128: arith[0].toString(),
      arithI64: arith[2].toString(),
      arithU128: arith[1].toString(),
      arithU64: arith[3].toString(),
      digest,
      vI128: echo.vI128.toString(),
      vI64: echo.vI64.toString(),
      vU128: echo.vU128.toString(),
      vU64: echo.vU64.toString(),
    };
  });
});

await runCase("floats_parity", "marshaling", () => {
  const f32MinSubnormal = new Float32Array(new Uint32Array([1]).buffer)[0];
  const f64MinSubnormal = new Float64Array(new BigUint64Array([1n]).buffer)[0];
  const f32Max = new Float32Array(new Uint32Array([0x7f7fffff]).buffer)[0];
  const inputs = [
    [0.0, 0.0],
    [-0.0, -0.0],
    [NaN, NaN],
    [Infinity, Infinity],
    [-Infinity, -Infinity],
    [f32MinSubnormal, f64MinSubnormal],
    [f32Max, Number.MAX_VALUE],
    [-123.5, -9876543210.125],
  ];
  parityDigest.floats = inputs.map(([x32, x64]) => {
    const r = core.floatParity(x32, x64);
    if (Object.is(x64, -0)) {
      assert.equal(Object.is(r.f64Val, -0), true, "-0.0 must preserve sign via Object.is");
      assert.equal(Object.is(r.f32Val, -0), true, "-0.0 f32 must preserve sign via Object.is");
    }
    return {
      f32Bits: Number.isNaN(r.f32Val) ? "NaN" : r.f32Bits,
      f32Tag: f32Tag(r.f32Val),
      f64Bits: Number.isNaN(r.f64Val) ? "NaN" : r.f64Bits.toString(),
      f64IsInfinite: r.f64IsInfinite,
      f64IsNan: r.f64IsNan,
      f64IsSignNegative: Number.isNaN(r.f64Val) ? "NaN" : r.f64IsSignNegative,
      f64Tag: f64Tag(r.f64Val),
    };
  });
});

await runCase("strings_parity", "marshaling", () => {
  const inputs = [
    "",
    "hello world",
    "café naïve résumé",
    "Привет мир",
    "日本語テスト",
    "🚀🔥✨",
    "👨‍👩‍👧‍👦",
    "a\0b\0c",
    "__proto__",
    "constructor",
    "toString",
    "valueOf",
    "$foo",
    "hasOwnProperty",
  ];
  parityDigest.strings = inputs.map((s) => {
    const owned = core.stringParity(s);
    const borrowed = core.strRefParity(s);
    assert.deepEqual(owned, borrowed, `String vs &str mismatch for ${JSON.stringify(s)}`);
    return {
      byteLen: owned.byteLen,
      charCount: owned.charCount,
      echoed: owned.echoed,
      reversedChars: owned.reversedChars,
      utf8Hex: owned.utf8Hex,
    };
  });
});

await runCase("bytes_and_uint8array_parity", "marshaling", () => {
  const smallU8 = new Uint8Array([0, 1, 127, 128, 255]);
  const largeU8 = new Uint8Array(2048);
  for (let i = 0; i < 2048; i++) largeU8[i] = (i * 37 + 13) & 0xff;

  const [bEmpty, bEmptyLen, bEmptyHash] = core.bytesVecParity(new Uint8Array(0));
  const [bSmall, bSmallLen, bSmallHash] = core.bytesVecParity(smallU8);
  const [bSmallArr, bSmallArrLen, bSmallArrHash] = core.bytesVecParity([0, 1, 127, 128, 255]);
  assert.deepEqual(bSmall, bSmallArr);
  assert.equal(bSmallLen, bSmallArrLen);
  assert.equal(bSmallHash, bSmallArrHash);

  // Mutation isolation: mutating caller buffer after passing must not affect returned data.
  smallU8[0] = 99;
  assert.equal(bSmall[0], 0);

  const [bLarge, bLargeLen, bLargeHash] = core.bytesVecParity(largeU8);
  const [sliceLen, sliceHash] = core.bytesSliceParity(largeU8);

  // JsUint8Array native Uint8Array round-trip + mutation isolation.
  const srcU8 = new Uint8Array([10, 20, 30, 250]);
  const dstU8 = core.jsUint8ArrayTransform(srcU8);
  assert.ok(dstU8 instanceof Uint8Array, "JsUint8Array must return a real Uint8Array");
  srcU8[0] = 0;
  assert.deepEqual(Array.from(dstU8), [10, 27, 44, 15]);
  dstU8[0] = 123;
  assert.equal(srcU8[0], 0);

  assert.ok(bEmpty instanceof Uint8Array, "Vec<u8> must marshal as Uint8Array");
  assert.ok(bSmall instanceof Uint8Array, "Vec<u8> must marshal as Uint8Array");
  assert.ok(bLarge instanceof Uint8Array, "Vec<u8> must marshal as Uint8Array");

  parityDigest.bytes_collections = {
    emptyHash: bEmptyHash,
    emptyLen: bEmptyLen,
    emptyOutLen: bEmpty.length,
    largeHash: bLargeHash,
    largeHead: Array.from(bLarge.slice(0, 8)),
    largeLen: bLargeLen,
    largeTail: Array.from(bLarge.slice(2040)),
    sliceHash,
    sliceLen,
    smallHash: bSmallHash,
    smallLen: bSmallLen,
    smallOut: Array.from(bSmall),
  };
  runtimeDigest.bytes_mutation_isolation = {
    vecAcceptsUint8ArrayAndArray: true,
    jsUint8ArrayIsUint8Array: true,
    jsUint8ArrayTransformed: [10, 27, 44, 15],
  };
});

await runCase("vec_array_tuple_parity", "marshaling", () => {
  const bigRow = Array.from({ length: 1200 }, (_, i) => i);
  const [nestedOut, nestedSum] = core.vecNestedParity([[], [-5, 0, 5], bigRow]);
  const [arrOut, tupOut] = core.arrayAndTupleParity([10, 20, 30, 40], [7, "pair", true]);
  parityDigest.vec_array_tuple = {
    arrOut,
    nestedLens: nestedOut.map((r) => r.length),
    nestedRow1: nestedOut[1],
    nestedRow2Tail: nestedOut[2][1199],
    nestedSum: nestedSum.toString(),
    tupOut,
  };
});

await runCase("maps_parity", "marshaling", () => {
  const hmStrIn = {
    alpha: 10,
    constructor: 20,
    toString: 30,
    valueOf: 40,
    $foo: 50,
    hasOwnProperty: 60,
  };
  const [hmStrOut, hmStrKeys, hmStrSum] = core.hashmapStrParity(hmStrIn, "alpha", 5);
  assert.equal(Object.prototype.hasOwnProperty.call(hmStrOut, "constructor"), true);
  assert.equal(Object.prototype.hasOwnProperty.call(hmStrOut, "toString"), true);
  assert.equal(hmStrOut["constructor"], 20);
  assert.equal(hmStrOut["toString"], 30);
  const hmStrEntries = hmStrKeys.map((k) => [k, hmStrOut[k]]);

  const hmI32In = new Map([[-42, "neg"]]);
  for (let i = 0; i < 1050; i++) hmI32In.set(i, `v${i}`);
  const [hmI32Out, hmI32Pairs] = core.hashmapI32Parity(hmI32In);
  assert.ok(hmI32Out instanceof Map, "HashMap<i32, String> must return JS Map");
  assert.equal(hmI32Out.size, 1051);
  assert.equal(hmI32Out.get(-84), "neg:-42");

  const [btStrEntries, btStrSum] = core.btreemapStrInParity({
    zeta: 1,
    alpha: 2,
    constructor: 3,
    toString: 4,
  });
  const btI32 = core.btreemapI32InParity(
    new Map([
      [100, "c"],
      [-5, "a"],
      [0, "b"],
    ]),
  );

  // BTreeMap<String, i32> direct return (Record<string, number>) including safe "__proto__" key!
  const btStrRetIn = Object.create(null);
  btStrRetIn["zeta"] = 1;
  btStrRetIn["alpha"] = 2;
  btStrRetIn["__proto__"] = 99;
  const btStrRetOut = core.btreemapStrReturnParity(btStrRetIn, "alpha", 8);
  assert.equal(Object.getPrototypeOf(btStrRetOut), Object.prototype);
  assert.equal(Object.prototype.hasOwnProperty.call(btStrRetOut, "__proto__"), true);
  assert.equal(Object.getOwnPropertyDescriptor(btStrRetOut, "__proto__")?.value, 99);
  const btStrRetEntries = Object.keys(btStrRetOut)
    .sort()
    .map((k) => [k, Object.getOwnPropertyDescriptor(btStrRetOut, k).value]);

  // BTreeMap<i32, String> direct return inside Result (JS Map<number, string> + Err throw)
  const btI32RetOut = core.btreemapI32ReturnParity(
    new Map([
      [100, "c"],
      [-5, "a"],
      [0, "b"],
    ]),
  );
  assert.ok(btI32RetOut instanceof Map, "BTreeMap<i32, String> return must be a JS Map");
  const btI32RetEntries = Array.from(btI32RetOut.entries());
  let btEmptyErr = null;
  try {
    core.btreemapI32ReturnParity(new Map());
  } catch (e) {
    btEmptyErr = e.message;
  }
  assert.equal(btEmptyErr, "empty-btreemap");

  parityDigest.maps = {
    btI32,
    btI32RetEntries,
    btStrEntries,
    btStrRetEntries,
    btStrSum: btStrSum.toString(),
    hmI32First: hmI32Pairs[0],
    hmI32Last: hmI32Pairs[hmI32Pairs.length - 1],
    hmI32Size: hmI32Out.size,
    hmStrEntries,
    hmStrSum: hmStrSum.toString(),
  };

  // Hard security & correctness assertion for HashMap<String, V> "__proto__" key preservation
  // (no silent drop of primitives and zero prototype pollution for object values).
  const protoIn = Object.create(null);
  protoIn["__proto__"] = 999;
  protoIn["ok"] = 1;
  const [protoOut, protoKeys, protoTotal] = core.hashmapStrParity(protoIn, "ok", 2);
  assert.ok(protoKeys.includes("__proto__"), "JS->Rust must preserve __proto__ key");
  assert.equal(protoTotal, 1002n, "Rust must see __proto__ value 999");
  assert.equal(
    Object.prototype.hasOwnProperty.call(protoOut, "__proto__"),
    true,
    "Rust->JS HashMap<String, i32> must preserve __proto__ as own property",
  );
  assert.equal(Object.getOwnPropertyDescriptor(protoOut, "__proto__")?.value, 999);
  assert.equal(Object.getPrototypeOf(protoOut), Object.prototype);

  const objOut = core.hashmapStructParity({}, "__proto__", 777, "polluted");
  assert.equal(
    Object.prototype.hasOwnProperty.call(objOut, "__proto__"),
    true,
    "Rust->JS HashMap<String, Struct> must preserve __proto__ as own property",
  );
  assert.equal(
    Object.getPrototypeOf(objOut),
    Object.prototype,
    "Rust->JS HashMap<String, Struct> must NEVER pollute prototype chain",
  );
  assert.deepEqual(Object.getOwnPropertyDescriptor(objOut, "__proto__")?.value, {
    errorCode: 777,
    detailMsg: "polluted",
  });
});

// ---------------------------------------------------------------------------
// 6. Async / Promise Boundary, Drop Guards Across .await, Concurrency
// ---------------------------------------------------------------------------
await runCase("async_resolve_reject_and_void", "async", async () => {
  const ok = await core.asyncCompute(7, "hello");
  assert.deepEqual(ok, { id: 7, label: "async:hello", value: 700 });

  let errMsg = null;
  try {
    await core.asyncCompute(8, "bad", true);
  } catch (e) {
    assert.ok(e instanceof Error);
    errMsg = e.message;
  }
  assert.equal(errMsg, "async-err:8:bad");

  core.clearDropLog();
  const voidVal = await core.asyncVoidOk("v1");
  assert.equal(voidVal, undefined);
  const voidDrops = core.takeDropLog();
  assert.deepEqual(voidDrops, ["void:v1"]);

  runtimeDigest.async_basic = { ok, errMsg, voidDrops };
});

await runCase("async_await_js_promise_and_drops", "async", async () => {
  core.clearDropLog();
  const resolved = await core.asyncAwaitJsPromise(
    "ok",
    new Promise((resolve) => setTimeout(() => resolve(21), 5)),
  );
  const okDrops = core.takeDropLog();
  assert.equal(resolved, 42);
  assert.deepEqual(okDrops, ["async-inner:ok", "async-outer:ok"]);

  core.clearDropLog();
  let rejStrMsg = null;
  try {
    await core.asyncAwaitJsPromise(
      "rej-str",
      new Promise((_, reject) => setTimeout(() => reject("host-nope"), 5)),
    );
  } catch (e) {
    rejStrMsg = e.message;
  }
  const rejStrDrops = core.takeDropLog();
  assert.equal(rejStrMsg, "awaited-rejected:rej-str:host-nope");
  assert.deepEqual(rejStrDrops, ["async-inner:rej-str", "async-outer:rej-str"]);

  core.clearDropLog();
  let rejErrMsg = null;
  try {
    await core.asyncAwaitJsPromise("rej-err", Promise.reject(new Error("host-err")));
  } catch (e) {
    rejErrMsg = e.message;
  }
  const rejErrDrops = core.takeDropLog();
  assert.equal(rejErrMsg, "awaited-rejected:rej-err:Error");
  assert.deepEqual(rejErrDrops, ["async-inner:rej-err", "async-outer:rej-err"]);

  // Panic after .await while holding DropGuards
  core.clearDropLog();
  let asyncPanicMsg = null;
  try {
    await core.asyncPanicAfterAwait("p1", Promise.resolve(1));
  } catch (e) {
    assert.ok(e instanceof Error);
    asyncPanicMsg = e.message;
  }
  const asyncPanicDrops = core.takeDropLog();
  assert.match(asyncPanicMsg ?? "", /async-ffi-panic:p1/);
  assert.deepEqual(asyncPanicDrops, ["async-panic-inner:p1", "async-panic-outer:p1"]);

  // Throwing JS callback after .await while holding DropGuards
  core.clearDropLog();
  const cbErr = new Error("async-cb-boom");
  let caughtCbErr = null;
  try {
    await core.asyncCallbackThrowAfterAwait("c1", Promise.resolve(1), () => {
      throw cbErr;
    });
  } catch (e) {
    caughtCbErr = e;
  }
  const asyncCbDrops = core.takeDropLog();
  assert.strictEqual(caughtCbErr, cbErr);
  assert.deepEqual(asyncCbDrops, ["async-cb-inner:c1", "async-cb-outer:c1"]);

  runtimeDigest.async_await_drops = {
    resolved,
    okDrops,
    rejStrMsg,
    rejStrDrops,
    rejErrMsg,
    rejErrDrops,
    asyncPanicMsg,
    asyncPanicDrops,
    asyncCbIdentity: true,
    asyncCbDrops,
  };
});

await runCase("async_concurrent_promise_all", "async", async () => {
  core.resetModuleState();
  core.clearDropLog();
  const count = 8;
  const resolvers = [];
  const tasks = Array.from({ length: count }, (_, id) => {
    let resolve;
    const promise = new Promise((r) => {
      resolve = r;
    });
    resolvers.push({ id, resolve });
    return core.asyncConcurrentWorker(id, promise, 100);
  });

  // Resolve in deterministic out-of-order pattern: evens descending, then odds ascending.
  const order = [6, 4, 2, 0, 1, 3, 5, 7];
  for (const idx of order) {
    resolvers[idx].resolve((idx + 1) * 3);
    // Let microtask queue drain between steps so completion seq & drop order are 100% deterministic across V8 & JSC.
    await new Promise((r) => setTimeout(r, 2));
  }

  const results = await Promise.all(tasks);
  const drops = core.takeDropLog();
  assert.equal(results.length, count);
  for (let i = 0; i < count; i++) {
    assert.equal(results[i].id, i);
    assert.equal(results[i].value, 1000 + i + (i + 1) * 3);
  }
  assert.deepEqual(
    drops,
    order.map((id) => `worker:${id}`),
  );
  runtimeDigest.async_concurrent = { results, drops };
});

// ---------------------------------------------------------------------------
// 7. Attribute-Discovered Multi-Chunk ESM & --npm package.json exports
// ---------------------------------------------------------------------------
await runCase("chunks_shared_state_and_isolation", "chunks", async () => {
  // Verify chunk isolation at ESM export surface
  assert.equal(typeof alpha.alphaPush, "function");
  assert.equal(typeof alpha.betaBump, "undefined", "alpha.mjs must not export betaBump");
  assert.equal(typeof beta.betaSummary, "function");
  assert.equal(typeof beta.alphaPush, "undefined", "beta.mjs must not export alphaPush");
  assert.equal(typeof counterWidget.ChunkCounter, "function");
  assert.equal(typeof workerRpc.rpcFetchSummary, "function");

  alpha.alphaReset();
  const s1 = alpha.alphaPush("boot", 10);
  const b1 = beta.betaBump(5);
  const cw = new counterWidget.ChunkCounter("w1", 7);
  const step = cw.stepBoth(3);
  const cwDesc = cw.describe();
  cw[Symbol.dispose]();
  let cwUaf = null;
  try {
    cw.describe();
  } catch (e) {
    cwUaf = e.message;
  }
  assert.match(cwUaf ?? "", /already freed/);

  const s2 = beta.betaSummary();
  const drops = beta.betaTakeDrops();
  const rpcOut = await workerRpc.rpcFetchSummary("rpc");
  assert.equal(rpcOut, "rpc:counter=25:items=1");

  const nodeObj = { node: "chunk-opaque" };
  const [echoedNode, sharedCount] = alpha.alphaEchoNode(nodeObj);
  assert.strictEqual(echoedNode, nodeObj);
  assert.equal(sharedCount, 25);

  parityDigest.chunks_shared_state = {
    b1,
    cwDesc,
    drops,
    s1Counter: s1.sharedCounter,
    s2Counter: s2.sharedCounter,
    s2ItemCount: s2.itemCount,
    s2Items: s2.items,
    step,
  };

  // Validate package.json "exports" map structure and live subpath import resolution!
  const pkgJson = JSON.parse(fs.readFileSync(path.join(chunksDir, "package.json"), "utf8"));
  assert.deepEqual(pkgJson.exports["./alpha"], {
    types: "./alpha.d.mts",
    import: "./alpha.mjs",
    default: "./alpha.mjs",
  });
  assert.deepEqual(pkgJson.exports["./beta"], {
    types: "./beta.d.mts",
    import: "./beta.mjs",
    default: "./beta.mjs",
  });
  assert.deepEqual(pkgJson.exports["./counter_widget"], {
    types: "./counter_widget.d.mts",
    import: "./counter_widget.mjs",
    default: "./counter_widget.mjs",
  });
  assert.deepEqual(pkgJson.exports["./worker_rpc"], {
    types: "./worker_rpc.d.mts",
    import: "./worker_rpc.mjs",
    default: "./worker_rpc.mjs",
  });
  assert.equal(pkgJson.exports["./shared"], undefined, "./shared must not be a public subpath");

  // Import via the staged npm consumer helper so bare package subpaths ("ffi_chunks/alpha", ...) resolve via package.json "exports"!
  const npmHelper = await import(pathToFileURL(path.join(npmConsumerDir, "resolve-subpaths.mjs")).href);
  const npmRes = await npmHelper.verifySubpaths();
  assert.equal(npmRes.summaryCounter, 22);
  assert.equal(npmRes.rpcOut, "npm:counter=22:items=1");
  assert.deepEqual(npmRes.drops, ["ChunkCounter:npm-w"]);

  runtimeDigest.chunks_and_npm = {
    cwUaf,
    rpcOut,
    opaqueIdentity: true,
    exportsKeys: Object.keys(pkgJson.exports).sort(),
    npmSubpaths: npmRes,
  };
});

// ---------------------------------------------------------------------------
// 8. Recursive Box<T> ADTs (depth 27 > MAX_DEPTH=16), Drop verification, direct Box
// ---------------------------------------------------------------------------
await runCase("recursive_box_adts_and_drop", "box_recursive", () => {
  let deepExpr = {
    TAG: "Add",
    _0: { TAG: "Var", _0: "x" },
    _1: { TAG: "Lit", _0: 7 },
  };
  for (let i = 0; i < 25; i++) {
    deepExpr =
      i % 3 === 0
        ? { TAG: "Neg", _0: deepExpr }
        : { TAG: "Add", _0: { TAG: "Lit", _0: i + 1 }, _1: deepExpr };
  }
  deepExpr = {
    TAG: "Let",
    name: "x",
    val: { TAG: "Lit", _0: 5 },
    body: deepExpr,
  };
  const [exprVal, exprEcho] = core.evalAndRoundtripExpr(deepExpr);
  assert.equal(typeof exprVal, "bigint");
  assert.deepEqual(normalizeExprTree(exprEcho), normalizeExprTree(deepExpr));

  const sampleTree = {
    label: "root",
    next: {
      label: "next-1",
      next: {
        label: "next-2",
        children: [],
      },
      children: [{ label: "next-1-child", children: [] }],
    },
    children: [
      { label: "c0", children: [{ label: "c0-0", children: [] }] },
      { label: "c1", children: [] },
    ],
  };
  const [treeCount, treeEcho] = core.roundtripTree(sampleTree);
  assert.equal(treeCount, 7);
  assert.equal(treeEcho.label, "v:root");
  assert.equal(treeEcho.next?.next?.label, "v:next-2");

  // Verify Rust Drop runs on EVERY JS-constructed Box<TrackedNode> with zero leaks/double-frees.
  core.clearDropLog();
  const trackedIn = {
    tag: "root",
    child: {
      tag: "l1",
      child: {
        tag: "l2",
        child: {
          tag: "l3",
          child: { tag: "leaf" },
        },
      },
    },
  };
  const trackedCount = core.consumeTrackedBox(trackedIn);
  const trackedDrops = core.takeDropLog();
  assert.equal(trackedCount, 5);
  assert.deepEqual(trackedDrops, [
    "TrackedNode:root",
    "TrackedNode:l1",
    "TrackedNode:l2",
    "TrackedNode:l3",
    "TrackedNode:leaf",
  ]);

  const [bxN, bxS, bxRec] = core.boxPrimitivesAndRecord(-17, "hi", sampleUser(true));
  assert.equal(bxN, 83);
  assert.equal(bxS, "hi:boxed");
  assert.equal(bxRec.userId, 42);

  parityDigest.recursive_box_adts = {
    boxDirectN: bxN,
    boxDirectRec: normalizeUser(bxRec),
    boxDirectS: bxS,
    exprEcho: normalizeExprTree(exprEcho),
    exprVal: exprVal.toString(),
    trackedCount,
    trackedDrops,
    treeCount,
    treeEcho: normalizeTreeNode(treeEcho),
  };
});

// ---------------------------------------------------------------------------
// 9. HashSet<T>, BTreeSet<T>, and nested struct HashSet<String> parity
// ---------------------------------------------------------------------------
await runCase("sets_parity", "marshaling", () => {
  const hsStrOut = core.hashsetStrParity(new Set(["__proto__", "constructor", "rust🦀", ""]), "extra");
  assert.ok(hsStrOut instanceof Set, "HashSet<String> must return JS Set");
  assert.equal(hsStrOut.has("__proto__"), true);
  assert.equal(hsStrOut.has("constructor"), true);
  assert.equal(hsStrOut.has("rust🦀"), true);
  assert.equal(hsStrOut.has(""), true);
  assert.equal(hsStrOut.has("extra"), true);
  const hsStr = Array.from(hsStrOut).sort(cmpCodePoints);

  const hsI32Out = core.hashsetI32Parity(new Set([-10, 0, 7, 42]));
  assert.ok(hsI32Out instanceof Set, "HashSet<i32> must return JS Set");
  const hsI32 = Array.from(hsI32Out).sort((a, b) => a - b);

  const btStrOut = core.btreesetStrParity(new Set(["zeta", "__proto__", "alpha", "🦀"]), "beta");
  assert.ok(btStrOut instanceof Set, "BTreeSet<String> must return JS Set");
  // Do NOT re-sort: verify JS Set preserves BTreeSet's exact sorted order!
  const btStr = Array.from(btStrOut);
  assert.deepEqual(btStr, ["__proto__", "alpha", "beta", "zeta", "🦀"]);

  let btStrEmptyErr = null;
  try {
    core.btreesetStrParity(new Set(), "x");
  } catch (e) {
    assert.ok(e instanceof Error);
    btStrEmptyErr = e.message;
  }
  assert.equal(btStrEmptyErr, "empty-btreeset");

  const btI32Out = core.btreesetI32Parity(new Set([50, -5, 0, 12]));
  assert.ok(btI32Out instanceof Set, "BTreeSet<i32> must return JS Set");
  // Exact sorted order from BTreeSet<i32>:
  const btI32 = Array.from(btI32Out);
  assert.deepEqual(btI32, [95, 100, 112, 150]);

  const bag = core.buildTagBag("ada", ["ts", "🦀"]);
  assert.equal(bag.owner, "ada");
  assert.ok(bag.tags instanceof Set, "Nested struct HashSet<String> field must return JS Set");
  assert.equal(bag.tags.has("__proto__"), true);
  const tagBagTags = Array.from(bag.tags).sort(cmpCodePoints);

  parityDigest.sets = {
    btI32,
    btStr,
    btStrEmptyErr,
    hsI32,
    hsStr,
    tagBagOwner: bag.owner,
    tagBagTags,
  };
});

const failed = cases.filter((c) => !c.ok);
const output = {
  engine: detectEngine(),
  passed: cases.length - failed.length,
  failed: failed.length,
  total: cases.length,
  cases,
  parityDigest,
  runtimeDigest,
  knownBugs,
};

console.log(JSON.stringify(output));
if (failed.length > 0) {
  process.exit(1);
}
