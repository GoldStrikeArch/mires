// Unit tests for runtime/shim.js CSPRNG primitive (`__rt.js_getrandom_bytes`).
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

const source = await readFile(new URL("./shim.js", import.meta.url), "utf8");

function makeRuntime(opts = {}) {
  const cryptoObj = "crypto" in opts ? opts.crypto : globalThis.crypto;
  const context = vm.createContext({
    crypto: cryptoObj,
    console,
  });
  vm.runInContext(source, context);
  return context.__rt;
}

test("js_getrandom_bytes returns 0 immediately when len === 0 even for dangling pointers", () => {
  const rt = makeRuntime({ crypto: undefined });
  assert.equal(rt.js_getrandom_bytes(1, 0), 0);
  assert.equal(rt.js_getrandom_bytes(null, 0), 0);
  assert.equal(rt.js_getrandom_bytes(undefined, 0), 0);
  assert.equal(rt.js_getrandom_bytes({ $b: Object.freeze([]), $o: 0 }, 0), 0);
});

test("js_getrandom_bytes returns CUSTOM_START + 1 (0x00020001) when WebCrypto is unavailable or throws", () => {
  const rtNoCrypto = makeRuntime({ crypto: undefined });
  const buf = new Uint8Array(8);
  assert.equal(rtNoCrypto.js_getrandom_bytes({ $b: buf, $o: 0 }, 8), 0x00020001);

  const rtNullCrypto = makeRuntime({ crypto: null });
  assert.equal(rtNullCrypto.js_getrandom_bytes({ $b: buf, $o: 0 }, 8), 0x00020001);

  const rtBrokenCrypto = makeRuntime({
    crypto: {
      getRandomValues() {
        throw new Error("simulated WebCrypto failure");
      },
    },
  });
  assert.equal(rtBrokenCrypto.js_getrandom_bytes({ $b: buf, $o: 0 }, 8), 0x00020001);
});

test("js_getrandom_bytes fills slot pointers over Array, Uint8Array, DataView, Proxy, and struct fields", () => {
  const rt = makeRuntime();

  // Plain JS Array slot with non-zero offset
  const arr = [0xaa, 0xaa, 0, 0, 0, 0, 0, 0, 0, 0, 0xbb, 0xbb];
  assert.equal(rt.js_getrandom_bytes({ $b: arr, $o: 2 }, 8), 0);
  assert.equal(arr[0], 0xaa);
  assert.equal(arr[1], 0xaa);
  assert.equal(arr[10], 0xbb);
  assert.equal(arr[11], 0xbb);
  assert.ok(arr.slice(2, 10).some((b) => b !== 0));

  // Uint8Array slot with non-zero offset
  const u8 = new Uint8Array(16);
  u8[0] = 0x55;
  u8[15] = 0x66;
  assert.equal(rt.js_getrandom_bytes({ $b: u8, $o: 2 }, 12), 0);
  assert.equal(u8[0], 0x55);
  assert.equal(u8[15], 0x66);
  assert.ok(u8.subarray(2, 14).some((b) => b !== 0));

  // Bare Uint8Array and bare JS Array
  const bareU8 = new Uint8Array(16);
  assert.equal(rt.js_getrandom_bytes(bareU8, 16), 0);
  assert.ok(bareU8.some((b) => b !== 0));

  const bareArr = new Array(16).fill(0);
  assert.equal(rt.js_getrandom_bytes(bareArr, 16), 0);
  assert.ok(bareArr.some((b) => b !== 0));

  // DataView slot
  const dv = new DataView(new ArrayBuffer(12));
  dv.setUint8(0, 0x77);
  dv.setUint8(11, 0x88);
  assert.equal(rt.js_getrandom_bytes({ $b: dv, $o: 1 }, 10), 0);
  assert.equal(dv.getUint8(0), 0x77);
  assert.equal(dv.getUint8(11), 0x88);
  let nonZeroDv = false;
  for (let i = 1; i <= 10; i++) {
    if (dv.getUint8(i) !== 0) nonZeroDv = true;
  }
  assert.ok(nonZeroDv);

  // Proxy view target
  const backing = new Uint8Array(8);
  let writes = 0;
  const proxy = new Proxy(backing, {
    set(target, prop, value) {
      writes += 1;
      target[prop] = value;
      return true;
    },
  });
  assert.equal(rt.js_getrandom_bytes({ $b: proxy, $o: 0 }, 8), 0);
  assert.equal(writes, 8);
  assert.ok(backing.some((b) => b !== 0));

  // Single-byte struct field slot (including "__proto__" without mutating prototype chain)
  const obj = { byte: -1 };
  assert.equal(rt.js_getrandom_bytes({ $b: obj, $o: "byte" }, 1), 0);
  assert.ok(obj.byte >= 0 && obj.byte <= 255);
  assert.equal(rt.js_getrandom_bytes({ $b: obj, $o: "byte" }, 2), 0x00020001);

  const protoObj = {};
  const origProto = Object.getPrototypeOf(protoObj);
  assert.equal(rt.js_getrandom_bytes({ $b: protoObj, $o: "__proto__" }, 1), 0);
  assert.equal(Object.getPrototypeOf(protoObj), origProto);
  assert.equal(Object.prototype.hasOwnProperty.call(protoObj, "__proto__"), true);
  assert.ok(protoObj.__proto__ >= 0 && protoObj.__proto__ <= 255);
});

test("js_getrandom_bytes chunks requests larger than 65536 bytes for WebCrypto quota safety", () => {
  const chunkSizes = [];
  let counter = 1;
  const mockCrypto = {
    getRandomValues(view) {
      assert.ok(view.byteLength <= 65536, `chunk exceeded 65536 bytes: ${view.byteLength}`);
      chunkSizes.push(view.byteLength);
      for (let i = 0; i < view.length; i++) {
        view[i] = (counter++ & 0xff) || 1;
      }
      return view;
    },
  };
  const rt = makeRuntime({ crypto: mockCrypto });

  const len = 140000;
  const dest = new Uint8Array(len + 4);
  dest[0] = 0xfe;
  dest[1] = 0xed;
  dest[len + 2] = 0xbe;
  dest[len + 3] = 0xef;

  assert.equal(rt.js_getrandom_bytes({ $b: dest, $o: 2 }, len), 0);
  assert.deepEqual(chunkSizes, [65536, 65536, 8928]);
  assert.equal(dest[0], 0xfe);
  assert.equal(dest[1], 0xed);
  assert.equal(dest[len + 2], 0xbe);
  assert.equal(dest[len + 3], 0xef);
  for (let i = 2; i < len + 2; i++) {
    assert.notEqual(dest[i], 0, `byte at index ${i} was not written`);
  }
});

test("box_val and box_val_nstr check borrows/liveness and avoid closures", () => {
  const rt = makeRuntime();
  const c = rt.box_new(42);
  assert.equal(rt.box_val(c), 42);
  rt.box_ref(c, () => {
    assert.equal(rt.box_val(c), 42);
  });
  rt.box_mut(c, () => {
    assert.throws(() => rt.box_val(c), /already mutably borrowed/);
  });
  rt.box_drop(c);
  assert.throws(() => rt.box_val(c), /already taken or dropped/);
  assert.throws(() => rt.box_val(null), { name: "TypeError", message: /invalid mires HostBox handle/ });

  const s = rt.box_new({ s: "hello", cap: 16 });
  const cloned = rt.box_val_nstr(s);
  assert.equal(cloned.s, "hello");
  assert.equal(cloned.cap, 5);
  assert.notEqual(cloned, s.$v);
  rt.box_mut(s, () => {
    assert.throws(() => rt.box_val_nstr(s), /already mutably borrowed/);
  });
});

test("nv_to_arr handles empty, exact, and over-capacity NativeVecs", () => {
  const rt = makeRuntime();
  const empty = rt.nv_to_arr({ buf: Object.freeze([]), len: 0 });
  assert.equal(empty.length, 0);
  const exact = [1, 2, 3];
  assert.equal(rt.nv_to_arr({ buf: exact, len: 3 }), exact);
  const over = [1, 2, undefined, undefined];
  const shrunk = rt.nv_to_arr({ buf: over, len: 2 });
  assert.equal(shrunk, over);
  assert.deepEqual(Array.from(shrunk), [1, 2]);
});

test("slice_from_parts, sfp, and pod_elem_view handle field slots and elemOff", () => {
  const rt = makeRuntime();
  const obj = { x: 1.5, y: 2.5 };
  const s1 = rt.sfp({ $b: obj, $o: "x" }, 1);
  assert.equal(s1.$o, 0);
  assert.equal(s1.$l, 1);
  assert.equal(s1.$b[0], 1.5);
  s1.$b[0] = 9.25;
  assert.equal(obj.x, 9.25);

  const pts = [{ x: 1, y: 2 }, { x: 3, y: 4 }];
  const dag = [0, ["s", [], [0, "x", 0, 1], [1, "y", 0, 1]]];
  const py = rt.pod_elem_view({ $b: pts, $o: 0 }, 2, dag, 1);
  assert.equal(py.$o, 1);
  assert.equal(py.$b[py.$o], 2);
  assert.equal(py.$b[py.$o + 1], 3);
  py.$b[py.$o + 2] = 40;
  assert.equal(pts[1].y, 40);
});

test("copy, copy_nonoverlapping, and write_bytes handle $w array window slots", () => {
  const rt = makeRuntime();
  // Nested-array src -> flat $w window dst (roaring Box<[u64; N]>::clone)
  const srcArr = [10n, 20n, 30n, 40n];
  const dstBuf = [0n, 0n, 0n, 0n];
  rt.copy_nonoverlapping(
    { $b: dstBuf, $o: 0, $w: 4 },
    { $b: [srcArr], $o: 0 },
    1,
    (e) => e.slice(),
  );
  assert.deepEqual(dstBuf, [10n, 20n, 30n, 40n]);

  // Flat $w window src -> nested-array dst
  const outNested = [[0n, 0n, 0n, 0n]];
  rt.copy_nonoverlapping(
    { $b: outNested, $o: 0 },
    { $b: dstBuf, $o: 0, $w: 4 },
    1,
    (e) => e.slice(),
  );
  assert.deepEqual(outNested[0], [10n, 20n, 30n, 40n]);

  // Overlapping flat $w copy (shift right by 1 element inside shared buffer)
  const ov = [1, 2, 3, 4, 5, 6];
  rt.copy({ $b: ov, $o: 2, $w: 2 }, { $b: ov, $o: 0, $w: 2 }, 2);
  assert.deepEqual(ov, [1, 2, 1, 2, 3, 4]);

  // write_bytes on flat $w window
  rt.write_bytes({ $b: dstBuf, $o: 0, $w: 4 }, 0, 1, [0n, 0n, 0n, 0n]);
  assert.deepEqual(dstBuf, [0n, 0n, 0n, 0n]);
});

test("pod_byte_view and pod_unbyte_view support wide scalar string leaves (PodScalars)", () => {
  const rt = makeRuntime();
  // struct Vertex { pos: [f32; 3], color: u32 } -> 16 bytes
  const dag = [
    "f32",
    ["a", 0, 4, 3],
    "u32",
    ["s", [], [0, "pos", 1, 12], [12, "color", 2, 4]],
  ];
  const verts = [{ pos: [1.0, -2.5, 0.25], color: 0x11223344 }];
  const bv = rt.pod_byte_view({ $b: verts, $o: 0 }, 16, dag, false);
  assert.equal(bv.$b[12], 0x44);
  assert.equal(bv.$b[13], 0x33);
  assert.equal(bv.$b[14], 0x22);
  assert.equal(bv.$b[15], 0x11);
  // Write through byte view -> mutates struct in place
  bv.$b[12] = 0x99;
  assert.equal(verts[0].color, 0x11223399);

  // Reverse pod_unbyte_view over raw Uint8Array
  const raw = new Uint8Array(16);
  for (let i = 0; i < 16; i++) raw[i] = bv.$b[i];
  const uv = rt.pod_unbyte_view({ $b: raw, $o: 0 }, 16, dag);
  assert.equal(uv.$b[0].pos[0], 1.0);
  assert.equal(uv.$b[0].pos[1], -2.5);
  assert.equal(uv.$b[0].color, 0x11223399);
  uv.$b[0].pos[2] = 4.0;
  uv.$b[0].color = 0xaabbccdd;
  assert.equal(raw[12], 0xdd);
  assert.equal(raw[15], 0xaa);
  const viewF32 = new DataView(raw.buffer).getFloat32(8, true);
  assert.equal(viewF32, 4.0);
});

test("unscale returns a lazy refuse view for non-heap sentinel buffers and unwindow/pod_window_slot guard numeric addresses", () => {
  const rt = makeRuntime();
  const ctrl = [255, 255, 255, 255, 255, 255, 255, 255];
  const p = { $b: ctrl, $o: 0 };
  const bad = rt.unscale(p, 8, () => ({}));
  // Metadata / provenance ops must succeed without dereferencing
  assert.equal(rt.ptr_eq(bad, p), true);
  assert.equal(rt.addr(bad, 8), rt.addr(p, 1));
  const scaled = rt.scale(bad, 8);
  assert.equal(scaled.$b, ctrl);
  assert.equal(scaled.$o, 0);
  assert.equal(rt.slice_from_parts(bad, 0).$l, 0);
  assert.equal(rt.erase_indirect(bad, 8).$b, bad.$b);
  // Any dereference or non-empty slice must abort with the exact unscale message
  assert.throws(() => bad.$b[0], /is not a byte view of 8-byte elements/);
  assert.throws(() => {
    bad.$b[0] = {};
  }, /is not a byte view of 8-byte elements/);
  assert.throws(() => rt.slice_from_parts(bad, 1), /is not a byte view of 8-byte elements/);
  // Numeric-address guards on pod_window_slot and unwindow
  assert.equal(rt.pod_window_slot(0, 9), 0);
  assert.equal(rt.pod_window_slot(null, 4), null);
  const dangling = rt.unwindow({ $b: 16, $o: 0 }, 8);
  assert.equal(rt.addr(dangling, 1), 16);
});

test("addr_diff(a, b, es) matches addr(a, es) - addr(b, es) without minting same-buffer addresses", () => {
  const rt = makeRuntime();
  const expectAddrDiff = (a, b, es) =>
    (((rt.addr(a, es) >>> 0) - (rt.addr(b, es) >>> 0)) >>> 0);

  // 1. Plain Array of 12-byte structs (es = 12): forward, reverse wrapping, and zero diff without minting
  const structs = [{ a: 0 }, { a: 1 }, { a: 2 }, { a: 3 }, { a: 4 }, { a: 5 }];
  const s5 = { $b: structs, $o: 5 };
  const s2 = { $b: structs, $o: 2 };
  assert.equal(rt.addr_diff(s5, s2, 12), 36);
  assert.equal(rt.addr_diff(s2, s5, 12), (-36) >>> 0);
  assert.equal(rt.addr_diff(s2, s2, 12), 0);
  assert.equal(rt.addr_diff(s2, { $b: structs, $o: 2 }, 12), 0);
  assert.equal(rt._addrs.has(structs), false, "same-buffer struct array must not mint address");
  assert.equal(rt.addr_diff(s5, s2, 12), expectAddrDiff(s5, s2, 12));
  assert.equal(rt.addr_diff(s2, s5, 12), expectAddrDiff(s2, s5, 12));

  // 2. TypedArrays (Uint16Array / Uint32Array / Float64Array) with es = 2 / 4 / 8
  const u16 = new Uint16Array(16);
  const u32 = new Uint32Array(16);
  const f64 = new Float64Array(8);
  assert.equal(rt.addr_diff({ $b: u16, $o: 9 }, { $b: u16, $o: 4 }, 2), 10);
  assert.equal(rt.addr_diff({ $b: u32, $o: 10 }, { $b: u32, $o: 3 }, 4), 28);
  assert.equal(rt.addr_diff({ $b: f64, $o: 6 }, { $b: f64, $o: 1 }, 8), 40);
  assert.equal(rt._addrs.has(u16), false);
  assert.equal(rt._addrs.has(u32), false);
  assert.equal(rt._addrs.has(f64), false);
  assert.equal(
    rt.addr_diff({ $b: u32, $o: 10 }, { $b: u32, $o: 3 }, 4),
    expectAddrDiff({ $b: u32, $o: 10 }, { $b: u32, $o: 3 }, 4),
  );

  // 3. Default 2-arg call (es === undefined -> step = 1)
  const u8 = new Uint8Array(32);
  assert.equal(rt.addr_diff({ $b: u8, $o: 20 }, { $b: u8, $o: 7 }), 13);
  assert.equal(rt._addrs.has(u8), false);

  // 4. Byte-scaled pointers ($s !== undefined): offsets are already in bytes regardless of es
  const scA = { $b: u32, $o: 20, $s: 4 };
  const scB = { $b: u32, $o: 8, $s: 4 };
  assert.equal(rt.addr_diff(scA, scB, 4), 12);
  assert.equal(rt.addr_diff(scA, scB, 12), 12);
  assert.equal(rt.addr_diff(scA, scB, 12), expectAddrDiff(scA, scB, 12));

  // 5. Retyped heap block: old raw byte pointers vs typed pointers with es = 12
  const rawAlloc = rt.alloc_zeroed(48, 4);
  const typedAlloc = rt.retype(rawAlloc, 12, () => ({ x: 0, y: 0, z: 0 }));
  const rawHi = { $b: rawAlloc.$b, $o: 24 };
  const rawLo = { $b: rawAlloc.$b, $o: 12 };
  const typedHi = { $b: typedAlloc.$b, $o: 3 };
  const typedLo = { $b: typedAlloc.$b, $o: 1 };
  assert.equal(rt.addr_diff(typedHi, typedLo, 12), 24);
  assert.equal(rt._addrs.has(typedAlloc.$b), false, "retyped typed-buf fast path must not mint");
  assert.equal(rt.addr_diff(rawHi, rawLo, 12), expectAddrDiff(rawHi, rawLo, 12));
  assert.equal(rt.addr_diff(rawHi, rawLo, 12), 12);
  assert.equal(rt.addr_diff(typedHi, typedLo, 12), expectAddrDiff(typedHi, typedLo, 12));

  // 6. Cross-buffer fallback with es = 12
  const otherStructs = [{ a: 10 }, { a: 11 }, { a: 12 }];
  const o2 = { $b: otherStructs, $o: 2 };
  assert.equal(rt.addr_diff(o2, s2, 12), expectAddrDiff(o2, s2, 12));
});

test("nstr_into_vec registers in _blocks for _blk_get, realloc, and dealloc", () => {
  const rt = makeRuntime();

  // Empty NativeString produces dangling cap=0 RawVec without allocating a block.
  const empty = rt.nstr_into_vec({ s: "", cap: 0 });
  assert.equal(empty.len, 0);
  assert.equal(empty.buf.inner.cap, 0);
  assert.equal(empty.buf.inner.ptr, 1);

  // Non-empty NativeString registers its Uint8Array in _blocks.
  const vec = rt.nstr_into_vec({ s: "hello", cap: 8 });
  assert.equal(vec.len, 5);
  assert.equal(vec.buf.inner.cap, 8);
  const ptr = vec.buf.inner.ptr;
  assert.equal(Object.prototype.toString.call(ptr.$b), "[object Uint8Array]");
  assert.equal(ptr.$b.length, 8);
  assert.deepEqual(Array.from(ptr.$b.subarray(0, 5)), [104, 101, 108, 108, 111]);

  const blk = rt._blk_get(ptr.$b);
  assert.ok(blk !== undefined, "nstr_into_vec buffer must be registered in _blocks");
  assert.equal(blk.bytes, 8);
  assert.equal(blk.es, 1);
  assert.equal(blk.fresh, false);
  assert.equal(blk.sk, "u8");

  // Realloc grows the registered Uint8Array cleanly and transfers block metadata.
  const grown = rt.realloc(ptr, 8, 1, 16);
  assert.equal(Object.prototype.toString.call(grown.$b), "[object Uint8Array]");
  assert.equal(grown.$b.length, 16);
  assert.deepEqual(Array.from(grown.$b.subarray(0, 5)), [104, 101, 108, 108, 111]);
  assert.equal(rt._blk_get(ptr.$b), undefined, "old buffer should be unregistered after realloc");
  assert.equal(rt._blk_get(grown.$b).bytes, 16);

  // Dealloc frees cleanly and rejects double-free.
  rt.dealloc(grown, 16, 1);
  assert.equal(rt._blk_get(grown.$b), undefined);
  assert.throws(() => rt.dealloc(grown, 16, 1), /cannot be deallocated/);

  // When _blocks is null (typed_heap = true), nstr_into_vec still succeeds cleanly.
  const rtNoBlocks = makeRuntime();
  rtNoBlocks._blocks = null;
  const v2 = rtNoBlocks.nstr_into_vec({ s: "ok", cap: 2 });
  assert.equal(v2.len, 2);
  assert.deepEqual(Array.from(v2.buf.inner.ptr.$b), [111, 107]);
});

test("read_byte/write_byte/read_byte_at/write_byte_at stay sound when _bv === null", () => {
  const rt = makeRuntime();
  rt._bv = null;

  // 1. Plain byte arrays and Uint8Arrays
  const u8 = new Uint8Array([10, 20, 250, 40]);
  assert.equal(rt.read_byte({ $b: u8, $o: 2 }), 250);
  rt.write_byte({ $b: u8, $o: 1 }, 99);
  assert.equal(rt.read_byte_at(u8, 1), 99);
  rt.write_byte_at(u8, 3, 77);
  assert.equal(u8[3], 77);

  // 2. In-place retyped wider scalar heap block (`_bv === null` retypes raw Array in-place!)
  const raw = rt.alloc(16, 4);
  const typed = rt.unscale_scalar(raw, 4, () => 0, "u32");
  assert.equal(typed.$b, raw.$b, "with _bv === null, unscale_scalar retypes raw Array in-place");
  typed.$b[0] = 0x12345678;
  assert.equal(rt.read_byte({ $b: raw.$b, $o: 0 }), 0x78);
  assert.equal(rt.read_byte({ $b: raw.$b, $o: 1 }), 0x56);
  assert.equal(rt.read_byte({ $b: raw.$b, $o: 2 }), 0x34);
  assert.equal(rt.read_byte({ $b: raw.$b, $o: 3 }), 0x12);
  assert.equal(rt.read_byte_at(raw.$b, 0, true), 0x78);
  rt.write_byte({ $b: raw.$b, $o: 1 }, 0xab);
  assert.equal(typed.$b[0], 0x1234ab78);
  rt.write_byte_at(raw.$b, 3, 0xfe);
  assert.equal(typed.$b[0], 0xfe34ab78);
  assert.equal(rt.read_byte({ $b: raw.$b, $o: 3 }, true), -2);

  // 3. In-place retyped non-scalar heap block still refuses byte reads/writes.
  const rawObj = rt.alloc(16, 8);
  rt.unscale(rawObj, 8, () => ({ x: 0 }));
  assert.throws(() => rt.read_byte(rawObj), /non-scalar/);
  assert.throws(() => rt.write_byte(rawObj, 1), /non-scalar/);
  assert.throws(() => rt.read_byte_at(rawObj.$b, 0), /non-scalar/);
  assert.throws(() => rt.write_byte_at(rawObj.$b, 0, 1), /non-scalar/);
});

test("_bstr_units plain-Array scratch fast path and short bstr_bytes -> bstr_of source cache", () => {
  for (const withBuffer of [true, false]) {
    const rt = makeRuntime(withBuffer ? {} : { Buffer: undefined });
    for (const len of [0, 1, 4, 16, 32, 33, 64, 512, 4096, 4097, 9000]) {
      const off = 3;
      const arr = new Array(off + len + 2);
      const i8 = new Int8Array(off + len + 2);
      let expected = "";
      for (let i = 0; i < len; i++) {
        const b = (i * 131 + 17) & 0xff;
        arr[off + i] = b;
        i8[off + i] = (b << 24) >> 24;
        expected += String.fromCharCode(b);
      }
      assert.equal(rt._bstr_units(arr, off, len), expected, `Array len=${len} withBuffer=${withBuffer}`);
      assert.equal(rt._bstr_units(i8, off, len), expected, `Int8Array len=${len} withBuffer=${withBuffer}`);
    }
  }

  // Short (<= 64B) `bstr_bytes(s)` populates `_bstr_src` so `bstr_of` hits the zero-copy
  // source cache without invoking `_bstr_units`.
  const rt = makeRuntime();
  let unitCalls = 0;
  const origUnits = rt._bstr_units;
  rt._bstr_units = (...args) => {
    unitCalls += 1;
    return origUnits(...args);
  };
  const s1 = "short_key_123";
  const s2 = "another_short_value_\x80\xff_end";
  const b1 = rt.bstr_bytes(s1);
  const b2 = rt.bstr_bytes(s2);
  // Latest short string hits `_bsrc_k`, earlier short string hits `_bstr_src` WeakMap.
  assert.equal(rt.bstr_of(b2.$b, 0, b2.$l), s2);
  assert.equal(rt.bstr_of(b1.$b, 0, b1.$l), s1);
  assert.equal(rt.bstr_of(b1.$b, 6, 3), "key");
  assert.equal(unitCalls, 0, "short bstr_of(bstr_bytes(s)) must hit _bstr_src without calling _bstr_units");
});

test("compact constant-table decoders: hex_u8, hex_u8_tuples, hex_u64, and av46_pairs", () => {
  const rt = makeRuntime();

  // 1. hex_u8(s)
  assert.equal(Object.prototype.toString.call(rt.hex_u8("")), "[object Uint8Array]");
  assert.equal(rt.hex_u8("").length, 0);
  const bytes = rt.hex_u8("00010a0f107f80feffABcdEF");
  assert.equal(Object.prototype.toString.call(bytes), "[object Uint8Array]");
  assert.deepEqual(Array.from(bytes), [0, 1, 10, 15, 16, 127, 128, 254, 255, 0xab, 0xcd, 0xef]);

  const toOuter2D = (arr) => Array.from(arr, (row) => Array.from(row));

  // 2. hex_u8_tuples(s, k)
  assert.deepEqual(toOuter2D(rt.hex_u8_tuples("", 2)), []);
  assert.deepEqual(toOuter2D(rt.hex_u8_tuples("14305765", 0)), []);
  assert.deepEqual(toOuter2D(rt.hex_u8_tuples("14305765", 2)), [[20, 48], [87, 101]]);
  assert.deepEqual(toOuter2D(rt.hex_u8_tuples("010203fffe00", 3)), [[1, 2, 3], [255, 254, 0]]);
  assert.deepEqual(toOuter2D(rt.hex_u8_tuples("00ff", 1)), [[0], [255]]);

  // 3. hex_u64(s) (big-endian 16-hex-char chunks)
  assert.deepEqual(Array.from(rt.hex_u64("")), []);
  assert.deepEqual(
    Array.from(rt.hex_u64("000000000000000000000000000000010123456789abcdefffffffffffffffff")),
    [0n, 1n, 0x0123456789abcdefn, 0xffffffffffffffffn],
  );

  // 4. av46_pairs(s): reference encoder over the exact 92 printable ASCII chars (0x21..=0x7E \ {'"', '\\'})
  const digitToChar = (d) => {
    assert.ok(d >= 0 && d < 92);
    const code = d === 0 ? 33 : d <= 57 ? d + 34 : d + 35;
    assert.ok(code >= 33 && code <= 126 && code !== 34 && code !== 92);
    return String.fromCharCode(code);
  };
  const encodeVarint46 = (v) => {
    assert.ok(Number.isSafeInteger(v) && v >= 0);
    const digits = [v % 46];
    let q = Math.floor(v / 46);
    while (q > 0) {
      digits.push(46 + (q % 46));
      q = Math.floor(q / 46);
    }
    digits.reverse();
    return digits.map(digitToChar).join("");
  };
  const encodeAv46Pairs = (pairs) => {
    let out = "";
    let cur = 0;
    for (const [lo, hi] of pairs) {
      for (const target of [lo, hi]) {
        const delta = target - cur;
        cur = target;
        const zz = delta >= 0 ? delta * 2 : -delta * 2 - 1;
        out += encodeVarint46(zz);
      }
    }
    return out;
  };

  assert.deepEqual(toOuter2D(rt.av46_pairs("")), []);
  assert.deepEqual(toOuter2D(rt.av46_pairs(encodeAv46Pairs([[0, 0]]))), [[0, 0]]);

  // Exercise every single one of the 92 alphabet characters (0..=45 terminal, 46..=91 continuation)
  // around the `"` (34) and `\` (92) boundaries!
  const allDigitPairs = [];
  for (let d = 0; d < 46; d++) {
    allDigitPairs.push([d, d * 46 + d]);
  }
  const encodedAll = encodeAv46Pairs(allDigitPairs);
  assert.equal(encodedAll.includes('"'), false, 'av46 encoding must never contain `"`');
  assert.equal(encodedAll.includes("\\"), false, "av46 encoding must never contain `\\`");
  assert.deepEqual(toOuter2D(rt.av46_pairs(encodedAll)), allDigitPairs);

  // Unicode-style sorted range table + negative deltas + full u32 range boundaries.
  const complexPairs = [
    [0x0041, 0x005a],
    [0x0061, 0x007a],
    [0x00aa, 0x00aa],
    [0x00b5, 0x00b5],
    [0x10000, 0x10ffff],
    [100, 50],
    [-123456, 987654],
    [0, 0xffffffff],
    [0xffffffff, 0],
  ];
  const encodedComplex = encodeAv46Pairs(complexPairs);
  assert.equal(encodedComplex.includes('"'), false);
  assert.equal(encodedComplex.includes("\\"), false);
  assert.deepEqual(toOuter2D(rt.av46_pairs(encodedComplex)), complexPairs);
});
