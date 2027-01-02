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
  // Wrapping an already-windowed PodFlat sub-array field (`slice::from_ref(&holder.buf)`) preserves aliasing.
  const podBuf = new Uint8Array([11, 22, 33, 44, 4]);
  const wrapped = rt.pod_window_slot({ $b: podBuf, $o: 0, $w: 4 });
  const arrRef = rt.array_ref(wrapped, 1, 4);
  assert.equal(arrRef.length, 1);
  assert.equal(arrRef[0][2], 33);
  arrRef[0][2] = 99;
  assert.equal(podBuf[2], 99);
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

test("Wave 1A: slice_from_parts fast wrapper matches slow path across all pointer shapes", () => {
  const rt = makeRuntime();

  // Fast path: plain Uint8Array & JS Array slots with numeric offset
  const u8 = new Uint8Array([10, 20, 30, 40]);
  const sU8 = rt.slice_from_parts({ $b: u8, $o: 1 }, 2);
  assert.equal(sU8.$b, u8);
  assert.equal(sU8.$o, 1);
  assert.equal(sU8.$l, 2);

  const sU8Byte = rt.slice_from_parts({ $b: u8, $o: 1 }, 2, 1);
  assert.equal(sU8Byte.$b, u8);
  assert.equal(sU8Byte.$o, 1);
  assert.equal(sU8Byte.$l, 2);

  // Slow paths: undefined + len === 0, dangling alignments, null/bare addr, numeric $b, field slot
  const undefZero = rt.slice_from_parts(undefined, 0);
  assert.equal(undefZero.$l, 0);
  assert.equal(Object.isFrozen(undefZero.$b), true);

  const dang = rt.slice_from_parts(8, 0);
  assert.equal(dang.$o, 0);
  assert.equal(dang.$l, 0);
  assert.equal(rt.addr(dang, 1), 8);

  const bareNum = rt.slice_from_parts(0, 0);
  assert.deepEqual({ ...bareNum }, { $b: 0, $o: 0, $l: 0 });

  const numBufSlot = rt.slice_from_parts({ $b: 4096, $o: 2, $es: 4 }, 3);
  assert.deepEqual({ ...numBufSlot }, { $b: 4104, $o: 0, $l: 3 });

  const obj = { a: 42 };
  const fieldSlice = rt.slice_from_parts({ $b: obj, $o: "a" }, 1);
  assert.equal(fieldSlice.$o, 0);
  assert.equal(fieldSlice.$l, 1);
  assert.equal(fieldSlice.$b[0], 42);

  // Slow path: scaled non-scalar pointer (len === 0 allowed, len > 0 aborts)
  const scaled = { $b: [{ x: 1 }], $o: 0, $s: 8 };
  assert.deepEqual({ ...rt.slice_from_parts(scaled, 0) }, { $b: scaled.$b, $o: 0, $l: 0, $s: 8 });
  assert.throws(() => rt.slice_from_parts(scaled, 1), /cannot view 8-byte non-scalar/);

  // Slow path: _unscale_refuse_of triggers after unscale on non-heap buffer
  const bad = rt.unscale({ $b: [1, 2, 3, 4], $o: 0 }, 4);
  assert.equal(rt.slice_from_parts(bad, 0).$l, 0);
  assert.throws(() => rt.slice_from_parts(bad, 1), /not a byte view/);

  // Slow path: wide byte view via _bv.slice when _bv is active
  rt._bv_enable;
  const words = new Uint32Array([0x11223344]);
  const erased = rt.erase({ $b: words, $o: 0 }, 4, "u32");
  const byteSlice = rt.slice_from_parts(erased, 4, 1);
  assert.equal(byteSlice.$b[0], 0x44);
  assert.equal(byteSlice.$b[3], 0x11);
  // Plain Uint8Array still takes fast path even after _bv_enable and _has_views === true
  const plainAfterBv = rt.slice_from_parts({ $b: u8, $o: 2 }, 2, 1);
  assert.equal(plainAfterBv.$b, u8);
  assert.equal(plainAfterBv.$o, 2);
  assert.equal(plainAfterBv.$l, 2);
});

test("Wave 1A: read_byte and read_byte_at fast Uint8Array path, retyped/freed guards, and signedness", () => {
  // Fresh runtime where _has_retyped === false and _has_freed_ta === false
  const rt = makeRuntime();

  // 1. Plain Uint8Array fast path (unsigned & signed)
  const u8 = new Uint8Array([0, 127, 128, 250, 255]);
  assert.equal(rt.read_byte({ $b: u8, $o: 1 }), 127);
  assert.equal(rt.read_byte({ $b: u8, $o: 2 }), 128);
  assert.equal(rt.read_byte({ $b: u8, $o: 2 }, true), -128);
  assert.equal(rt.read_byte({ $b: u8, $o: 3 }, true), -6);
  assert.equal(rt.read_byte({ $b: u8, $o: 4 }, true), -1);
  assert.equal(rt.read_byte_at(u8, 3), 250);
  assert.equal(rt.read_byte_at(u8, 3, true), -6);
  assert.equal(rt.read_byte_at(u8, 4, true), -1);

  // 2. Zero-copy alloc_zeroed(128, 4) -> Uint32Array keeps _has_retyped === false and reads LE bytes
  const zBig = rt.alloc_zeroed(128, 4);
  const zU32 = rt.unscale_scalar(zBig, 4, () => 0, "u32");
  zU32.$b[0] = 0xfe345678;
  assert.equal(rt.read_byte({ $b: zBig.$b, $o: 0 }), 0x78);
  assert.equal(rt.read_byte({ $b: zBig.$b, $o: 3 }), 0xfe);
  assert.equal(rt.read_byte({ $b: zBig.$b, $o: 3 }, true), -2);
  assert.equal(rt.read_byte_at(zBig.$b, 3, true), -2);
  // Out-of-bounds falls through to _bv_read and aborts
  assert.throws(() => rt.read_byte({ $b: zBig.$b, $o: 128 }), /out of bounds/);
  assert.throws(() => rt.read_byte_at(zBig.$b, -1), /out of bounds/);

  // 3. Freed JS Array has length === 0 -> still aborts with use-after-free while _has_freed_ta stays false
  const jsArr = rt.alloc(8, 1);
  jsArr.$b[0] = 77;
  assert.equal(rt.read_byte(jsArr), 77);
  assert.equal(rt.read_byte_at(jsArr.$b, 0), 77);
  rt.dealloc(jsArr, 8, 1);
  assert.throws(() => rt.read_byte(jsArr), /has been freed/);
  assert.throws(() => rt.read_byte_at(jsArr.$b, 0), /has been freed/);

  // 4. Retyping small alloc_zeroed (< 64B) flips _has_retyped = true; retyped buffer reads via slow path
  const zSmall = rt.alloc_zeroed(16, 4);
  const zSmallU32 = rt.unscale_scalar(zSmall, 4, () => 0, "u32");
  zSmallU32.$b[0] = 0xfe000011;
  assert.equal(rt.read_byte({ $b: zSmall.$b, $o: 0 }), 0x11);
  assert.equal(rt.read_byte({ $b: zSmall.$b, $o: 3 }, true), -2);
  assert.equal(rt.read_byte_at(zSmall.$b, 3, true), -2);
  // Plain Uint8Array STILL reads identically (both unsigned and signed) after _has_retyped = true
  assert.equal(rt.read_byte({ $b: u8, $o: 3 }), 250);
  assert.equal(rt.read_byte({ $b: u8, $o: 3 }, true), -6);
  assert.equal(rt.read_byte_at(u8, 3, true), -6);

  // 5. Retyping alloc_zeroed to non-scalar aborts on read_byte / read_byte_at
  const zObj = rt.alloc_zeroed(16, 8);
  rt.unscale(zObj, 8, () => ({ x: 0 }));
  assert.throws(() => rt.read_byte(zObj), /non-scalar/);
  assert.throws(() => rt.read_byte_at(zObj.$b, 0), /non-scalar/);

  // 6. Freeing TypedArray flips _has_freed_ta = true; freed TypedArray aborts while live ones still work
  const zFreed = rt.alloc_zeroed(16, 1);
  zFreed.$b[0] = 200;
  assert.equal(rt.read_byte(zFreed, true), -56);
  rt.dealloc(zFreed, 16, 1);
  assert.throws(() => rt.read_byte(zFreed), /has been freed/);
  assert.throws(() => rt.read_byte_at(zFreed.$b, 0), /has been freed/);
  assert.equal(rt.read_byte({ $b: u8, $o: 3 }, true), -6);
  assert.equal(rt.read_byte_at(u8, 3, true), -6);

  // 7. Scaled non-scalar pointer and byte view Proxy
  assert.throws(() => rt.read_byte({ $b: [{ a: 1 }], $o: 0, $s: 8 }), /non-scalar/);
  const bvPtr = rt.scale_scalar({ $b: new Uint32Array([0xfe123456]), $o: 0 }, 4, "u32", false);
  assert.equal(rt.read_byte(bvPtr), 0x56);
  assert.equal(rt.read_byte({ $b: bvPtr.$b, $o: 3 }, true), -2);
  assert.equal(rt.read_byte_at(bvPtr.$b, 3, true), -2);
});

test("Wave 1A: bstr_slice, 32-slot direct-mapped _bshort cache, and symbol-free short Uint8Arrays", () => {
  const jobs = [];
  const ctx = vm.createContext({
    console,
    Uint8Array,
    queueMicrotask: (fn) => jobs.push(fn),
  });
  vm.runInContext(source, ctx);
  const rt = ctx.__rt;

  // 1. bstr_slice works before bstr_bytes is ever called (_bsub_prop === null)
  assert.equal(rt.bstr_slice("abcdef", 1, 4), "bcd");
  assert.equal(rt.bstr_slice("abcdef", 2), "cdef");

  // 2. bstr_slice propagates parent byte views ONLY for slices > 64 bytes
  let doc = "";
  for (let i = 0; i < 200; i++) doc += String.fromCharCode(65 + (i % 26));
  const docView = rt.bstr_bytes(doc);
  const longSlice = rt.bstr_slice(doc, 20, 120); // length 100 > 64
  assert.equal(longSlice.length, 100);
  const longSliceView = rt.bstr_bytes(longSlice);
  assert.equal(longSliceView.$b, docView.$b);
  assert.equal(longSliceView.$o, 20);
  assert.equal(longSliceView.$l, 100);

  const shortSlice = rt.bstr_slice(doc, 10, 40); // length 30 <= 64
  assert.equal(shortSlice.length, 30);
  const shortSliceView = rt.bstr_bytes(shortSlice);
  // Short slice was NOT propagated via _bsub_prop, so it owns a fresh 30-byte buffer
  assert.notEqual(shortSliceView.$b, docView.$b);
  assert.equal(shortSliceView.$l, 30);

  // 3. 32-slot direct-mapped _bshort cache holds >8 distinct short strings without expando symbols
  const entries = [];
  for (let i = 0; i < 24; i++) {
    const token = String.fromCharCode(65 + i) + "-tok-" + String.fromCharCode(97 + ((i * 3) % 26));
    const rec = rt.bstr_bytes(token);
    assert.deepEqual(
      Object.getOwnPropertySymbols(rec.$b),
      [],
      "short bstr_bytes Uint8Array must have zero expando Symbol properties",
    );
    entries.push([token, rec]);
  }
  for (const [token, rec] of entries) {
    assert.equal(rt.bstr_bytes(token), rec);
  }
  // bstr_bytes_const also keeps Uint8Array free of expando Symbols while detach_str_memo still copies
  const cRec = rt.bstr_bytes_const("const-token");
  assert.deepEqual(Object.getOwnPropertySymbols(cRec.$b), []);
  const cDet = rt.detach_str_memo(cRec);
  assert.notEqual(cDet.$b, cRec.$b);

  // detach_str_memo still isolates short bstr_bytes buffers via _str_memo_bufs WeakSet
  const [firstTok, firstRec] = entries[0];
  const det = rt.detach_str_memo(firstRec);
  assert.notEqual(det.$b, firstRec.$b);
  det.$b[0] ^= 0xff;
  assert.equal(rt.bstr_bytes(firstTok).$b[0], firstTok.charCodeAt(0));

  // 4. Microtask flush clears all 32 slots cleanly (subsequent calls allocate fresh views)
  assert.equal(jobs.length, 1);
  jobs.shift()();
  const afterClear = rt.bstr_bytes(firstTok);
  assert.notEqual(afterClear, firstRec);
  assert.notEqual(afterClear.$b, firstRec.$b);
});

test("Wave 1A: _fast_sym toggle in _boxes and note_prefix preserves frozen/proto/deepStrictEqual semantics", () => {
  // Default _fast_sym === false: non-enumerable symbols stay invisible to assert.deepStrictEqual & spread
  const rtSlow = makeRuntime();
  assert.equal(rtSlow._fast_sym, false);
  const a = { x: 1, y: 2 };
  const slotA = rtSlow.box(a);
  assert.deepStrictEqual(a, { x: 1, y: 2 });
  assert.deepStrictEqual({ ...a }, { x: 1, y: 2 });
  assert.equal(rtSlow._boxes.get(a), slotA);

  const pSlow = { f: 10 };
  rtSlow.note_prefix(pSlow, ["f"]);
  assert.deepStrictEqual(pSlow, { f: 10 });
  assert.deepEqual(rtSlow._offset0_of.get(pSlow), ["f"]);

  // Direct mode _fast_sym === true: direct assignment inside strict mode + WeakMap fallback on frozen/sealed
  const rtFast = makeRuntime();
  rtFast._fast_sym = true;
  const b = { x: 3 };
  const slotB = rtFast.box(b);
  assert.equal(rtFast._boxes.get(b), slotB);
  assert.equal(rtFast._boxes.has(b), true);
  assert.equal(Object.keys(b).length, 1);
  // Own symbol IS enumerable in fast mode (proving direct assignment ran)
  const bSyms = Object.getOwnPropertySymbols(b);
  assert.equal(bSyms.length, 1);
  assert.equal(Object.getOwnPropertyDescriptor(b, bSyms[0]).enumerable, true);

  // Frozen, sealed, and non-extensible objects must throw under strict mode and fall back to WeakMap
  for (const locked of [Object.freeze({ k: 1 }), Object.seal({ k: 2 }), Object.preventExtensions({ k: 3 })]) {
    const slotLocked = rtFast.box(locked);
    assert.equal(rtFast._boxes.get(locked), slotLocked);
    assert.equal(rtFast._boxes.has(locked), true);
    assert.equal(rtFast._boxes.delete(locked), true);
    assert.equal(rtFast._boxes.has(locked), false);

    rtFast.note_prefix(locked, ["k"]);
    assert.deepEqual(rtFast._offset0_of.get(locked), ["k"]);
  }

  // Prototype inheritance isolation in fast mode
  const parent = { p: 1 };
  const child = Object.create(parent);
  rtFast.box(parent);
  assert.equal(rtFast._boxes.has(child), false);
  const childSlot = rtFast.box(child);
  assert.equal(rtFast._boxes.get(child), childSlot);
  assert.notEqual(rtFast._boxes.get(parent), childSlot);

  rtFast.note_prefix(parent, ["p"]);
  assert.equal(rtFast._offset0_of.get(child), undefined);
  rtFast.note_prefix(child, ["c"]);
  assert.deepEqual(rtFast._offset0_of.get(parent), ["p"]);
  assert.deepEqual(rtFast._offset0_of.get(child), ["c"]);
});

test("POD DAG compact _dag_sig, lazy Proxy _dag_alias, phase-keyed pod_unbyte_view, and compiled byte/elem path tables", () => {
  const rt = makeRuntime();
  // Binary-tree 4-byte POD struct: Tree4 { l: { a: u8, b: i8 }, r: { a: u8, b: i8 } } with a ZST field.
  const dag1 = [
    0,
    1,
    ["s", ["z"], [0, "a", 0, 1], [1, "b", 1, 1]],
    ["s", [], [0, "l", 2, 2], [2, "r", 2, 2]],
  ];
  const dag1Clone = JSON.parse(JSON.stringify(dag1));
  const id1 = rt._dag_sig(dag1);
  assert.equal(typeof id1, "number");
  assert.equal(rt._dag_sig(dag1Clone), id1);

  // Phase-keyed pod_unbyte_view shares one view Proxy across aligned chunk offsets.
  const raw = new Uint8Array([10, 250, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
  const uv0 = rt.pod_unbyte_view({ $b: raw, $o: 0 }, 4, dag1);
  const uv1 = rt.pod_unbyte_view({ $b: raw, $o: 4 }, 4, dag1);
  assert.equal(uv0.$b, uv1.$b);
  assert.equal(uv0.$o, 0);
  assert.equal(uv1.$o, 1);

  // Lazy _dag_alias preserves own-property semantics, child identity, overwrite, and Object.assign.
  const el0 = uv0.$b[uv0.$o];
  const el1 = uv1.$b[uv1.$o];
  assert.equal(el0.l, el0.l);
  assert.equal(el0.l.a, 10);
  assert.equal(el0.l.b, -6);
  assert.equal(el0.r.a, 30);
  assert.equal(el0.r.b, 40);
  assert.equal(Object.prototype.hasOwnProperty.call(el0, "l"), true);
  assert.equal(Object.prototype.hasOwnProperty.call(el0.l, "z"), true);
  assert.equal(Object.keys(el0).join(","), "l,r");
  assert.equal(Object.keys(el0.l).join(","), "z,a,b");
  const assigned = Object.assign({}, el0.l);
  assert.equal(assigned.a, 10);
  assert.equal(assigned.b, -6);
  assert.equal(Object.prototype.hasOwnProperty.call(assigned, "z"), true);
  assert.equal(assigned.z, undefined);
  const cloned = rt._dag_clone(dag1, 3, el0);
  assert.equal(cloned.l.a, 10);
  assert.equal(cloned.l.b, -6);
  assert.equal(cloned.r.a, 30);
  assert.equal(cloned.r.b, 40);
  assert.equal(Object.prototype.hasOwnProperty.call(cloned.l, "z"), true);

  // O(1) pod_byte_view unwrap through _boxes + Symbol-backed _unbyte_elem_of.
  const bvUnwrap = rt.pod_byte_view(rt.box(el1), 4, dag1, false);
  assert.equal(bvUnwrap.$b, raw);
  assert.equal(bvUnwrap.$o, 4);

  // Fast alias-to-alias copy (non-overlapping AND overlapping) + plain struct _dag_write_sub copy.
  uv0.$b[2] = el0;
  assert.deepEqual(Array.from(raw.slice(8, 12)), [10, 250, 30, 40]);
  const uvShift = rt.pod_unbyte_view({ $b: raw, $o: 2 }, 4, dag1);
  uvShift.$b[0] = el0; // overlapping write [0..4] -> [2..6]
  assert.deepEqual(Array.from(raw.slice(2, 6)), [10, 250, 30, 40]);

  uv0.$b[0] = { l: { z: undefined, a: 1, b: -2 }, r: { z: undefined, a: 3, b: 4 } };
  assert.deepEqual(Array.from(raw.slice(0, 4)), [1, 254, 3, 4]);

  // overwrite(plain, alias) and overwrite(alias, plain) both preserve all fields.
  const plainTarget = { l: { z: undefined, a: 0, b: 0 }, r: { z: undefined, a: 0, b: 0 } };
  rt.overwrite(plainTarget, el0);
  assert.equal(plainTarget.l.a, 1);
  assert.equal(plainTarget.l.b, -2);
  rt.overwrite(el0, { l: { z: undefined, a: 7, b: -8 }, r: { z: undefined, a: 9, b: 11 } });
  assert.deepEqual(Array.from(raw.slice(0, 4)), [7, 248, 9, 11]);

  // Compiled byte-path table on plain JS struct + MaybeUninit lazy init fallback + i8 signedness.
  const arr = [undefined];
  const bvPlain = rt.pod_byte_view({ $b: arr, $o: 0 }, 4, dag1, false);
  assert.equal(bvPlain.$b[0], undefined);
  bvPlain.$b[0] = 0xab;
  bvPlain.$b[1] = 0xff;
  assert.equal(arr[0].l.a, 0xab);
  assert.equal(arr[0].l.b, -1);
  assert.equal(bvPlain.$b[0], 0xab);
  assert.equal(bvPlain.$b[1], 0xff);
  const bvSigned = rt.pod_byte_view({ $b: arr, $o: 0 }, 4, dag1, true);
  assert.equal(bvSigned.$b[0], -85);
  assert.equal(bvSigned.$b[1], -1);

  // Symmetric pod_unelem_view + pod_elem_view compiled path table and alias-to-alias copy.
  const elemDag = [0, ["s", [], [0, "x", 0, 1], [1, "y", 0, 1]]];
  const fBuf = new Float64Array([1.5, 2.5, 3.5, 4.5, 0, 0]);
  const ue0 = rt.pod_unelem_view({ $b: fBuf, $o: 0 }, 2, elemDag);
  assert.equal(ue0.$b[0].x, 1.5);
  assert.equal(ue0.$b[0].y, 2.5);
  assert.equal(Object.prototype.hasOwnProperty.call(ue0.$b[0], "x"), true);
  ue0.$b[2] = ue0.$b[0];
  assert.deepEqual(Array.from(fBuf.slice(4, 6)), [1.5, 2.5]);
  const peUnwrap = rt.pod_elem_view(rt.box(ue0.$b[1]), 2, elemDag);
  assert.equal(peUnwrap.$b, fBuf);
  assert.equal(peUnwrap.$o, 2);
});

test("unwindow 1-element plain-Array fast path avoids Proxy while preserving multi-row, mismatch, heap, and view soundness", () => {
  const rt = makeRuntime();

  // 1. 1-element plain-Array cell `[ [u8; 4] ]` with matching width=4 unwraps directly without Proxy
  const inner = [10, 20, 30, 40];
  const cell = [inner];
  const uw = rt.unwindow({ $b: cell, $o: 0 }, 4);
  assert.equal(uw.$b, inner);
  assert.equal(uw.$o, 0);
  assert.equal(uw.$b[rt._view_sym], undefined);
  uw.$b[2] = 99;
  assert.equal(inner[2], 99);

  // 2. Multi-element 2D array still flattens via _flatten_view across rows
  const mat = [[1, 2], [3, 4]];
  const flatMat = rt.unwindow({ $b: mat, $o: 0 }, 2);
  assert.notEqual(flatMat.$b, mat[0]);
  assert.equal(flatMat.$b[rt._view_sym], 1);
  assert.equal(flatMat.$b[0], 1);
  assert.equal(flatMat.$b[3], 4);
  flatMat.$b[2] = 77;
  assert.equal(mat[1][0], 77);

  // 3. Width mismatch (nested `[[[u8; 2]; 2]; 1]` asked for width=4) does NOT bypass _flatten_view
  const nested = [[[1, 2], [3, 4]]];
  const flatNested = rt.unwindow({ $b: nested, $o: 0 }, 4);
  assert.notEqual(flatNested.$b, nested[0]);
  assert.equal(flatNested.$b[rt._view_sym], 1);

  // 4. Heap-registered 1-element array unwraps directly without Proxy while tagging `_flatten_view_of`
  //    so `addr`, `realloc`, and `dealloc` stay sound; multi-element heap arrays still use `_flatten_view`.
  const heapArr = [[5, 6, 7, 8]];
  const heapSlot = rt._register(heapArr, 16, false, 16);
  const flatHeap = rt.unwindow(heapSlot, 4);
  assert.equal(flatHeap.$b, heapArr[0]);
  assert.equal(flatHeap.$b[rt._view_sym], 1);
  assert.equal(rt._flatten_view_of.get(flatHeap.$b).buf, heapArr);
  assert.equal(flatHeap.$b[3], 8);
  assert.equal(rt.addr(flatHeap, 4), rt.addr(heapSlot, 16));
  rt.dealloc(flatHeap, 16, 4);
  assert.equal(heapArr[rt._freed], true);
  assert.equal(flatHeap.$b[rt._freed], true);

  const multiHeap = [[5, 6, 7, 8], [9, 10, 11, 12]];
  const multiSlot = rt._register(multiHeap, 32, false, 16);
  const flatMulti = rt.unwindow(multiSlot, 4);
  assert.notEqual(flatMulti.$b, multiHeap[0]);
  assert.equal(flatMulti.$b[rt._view_sym], 1);
  assert.equal(flatMulti.$b[5], 10);
});

test("write_bytes never aliases mutable TypedArray, Array, or Object zero values across slots", () => {
  const rt = makeRuntime();

  // 1. PodFlat-style Uint8Array zero template over fast-path Array destination
  const taSlots = [undefined, undefined, undefined];
  const zeroTa = new Uint8Array(4);
  rt.write_bytes({ $b: taSlots, $o: 0 }, 0, 3, zeroTa);
  assert.ok(taSlots[0] instanceof Uint8Array);
  assert.ok(taSlots[1] instanceof Uint8Array);
  assert.ok(taSlots[2] instanceof Uint8Array);
  assert.notEqual(taSlots[0], taSlots[1]);
  assert.notEqual(taSlots[1], taSlots[2]);
  assert.notEqual(taSlots[0], zeroTa);
  taSlots[0][1] = 42;
  assert.equal(taSlots[1][1], 0);
  assert.equal(taSlots[2][1], 0);

  // 2. Plain Array and nested Object zero templates over fast-path destination
  const arrSlots = [undefined, undefined];
  rt.write_bytes({ $b: arrSlots, $o: 0 }, 0, 2, [0, new Uint8Array(2)]);
  assert.notEqual(arrSlots[0], arrSlots[1]);
  assert.notEqual(arrSlots[0][1], arrSlots[1][1]);
  arrSlots[0][0] = 7;
  arrSlots[0][1][0] = 9;
  assert.equal(arrSlots[1][0], 0);
  assert.equal(arrSlots[1][1][0], 0);

  const objSlots = [undefined, undefined];
  rt.write_bytes({ $b: objSlots, $o: 0 }, 0, 2, { a: 0, b: new Uint8Array(2) });
  assert.notEqual(objSlots[0], objSlots[1]);
  assert.notEqual(objSlots[0].b, objSlots[1].b);
  objSlots[0].a = 11;
  objSlots[0].b[1] = 22;
  assert.equal(objSlots[1].a, 0);
  assert.equal(objSlots[1].b[1], 0);

  // 3. Slow path through a _flatten_view Proxy (non-fast-path destination)
  const nestedRows = [[undefined, undefined], [undefined, undefined]];
  const flatView = rt.unwindow({ $b: nestedRows, $o: 0 }, 2);
  rt.write_bytes(flatView, 0, 4, new Uint8Array(3));
  assert.notEqual(nestedRows[0][0], nestedRows[0][1]);
  assert.notEqual(nestedRows[0][0], nestedRows[1][0]);
  nestedRows[0][0][2] = 55;
  assert.equal(nestedRows[0][1][2], 0);
  assert.equal(nestedRows[1][0][2], 0);
});

test("copy and copy_nonoverlapping stay sound after freeing Uint8Arrays and creating views", () => {
  const rt = makeRuntime();

  // Trigger both `_has_freed_ta = true` and `_has_views = true`
  const freedTa = rt.alloc_zeroed(16, 1);
  rt.dealloc(freedTa, 16, 1);
  const dummyView = rt.unwindow({ $b: [[1, 2], [3, 4]], $o: 0 }, 2);
  assert.equal(dummyView.$b[rt._view_sym], 1);

  // 1. Live unregistered Uint8Array -> live registered Uint8Array (both <=32 and >32 bytes)
  const dstReg = rt.t_alloc_ta_blk(64, 0);
  const srcStack = new Uint8Array(64);
  for (let i = 0; i < 64; i++) srcStack[i] = (i * 3) & 255;
  rt.copy_nonoverlapping({ $b: dstReg.$b, $o: 4 }, { $b: srcStack, $o: 2 }, 8);
  assert.deepEqual(Array.from(dstReg.$b.slice(4, 12)), Array.from(srcStack.slice(2, 10)));
  rt.copy_nonoverlapping({ $b: dstReg.$b, $o: 0 }, { $b: srcStack, $o: 0 }, 64);
  assert.deepEqual(Array.from(dstReg.$b), Array.from(srcStack));

  // 2. Overlapping copy on Uint8Array & Uint32Array after _has_freed_ta + _has_views
  rt.copy({ $b: dstReg.$b, $o: 2 }, { $b: dstReg.$b, $o: 0 }, 6);
  assert.deepEqual(Array.from(dstReg.$b.slice(2, 8)), Array.from(srcStack.slice(0, 6)));

  const u32Dst = new Uint32Array(40);
  const u32Src = new Uint32Array(40);
  for (let i = 0; i < 40; i++) u32Src[i] = 1000 + i;
  rt.copy_nonoverlapping({ $b: u32Dst, $o: 0 }, { $b: u32Src, $o: 0 }, 40);
  assert.deepEqual(Array.from(u32Dst), Array.from(u32Src));

  // 3. Use-after-free on freedTa MUST still abort fail-closed
  assert.throws(
    () => rt.copy_nonoverlapping(freedTa, { $b: srcStack, $o: 0 }, 4),
    /heap block that has been freed/,
  );
  assert.throws(
    () => rt.copy_nonoverlapping({ $b: srcStack, $o: 0 }, freedTa, 4),
    /heap block that has been freed/,
  );
  rt.dealloc(dstReg, 64, 1);
});

test("ptr_eq matches boxed aggregate pointer against field-slot pointer carrying $bo (plain and _bv)", () => {
  for (const withBv of [false, true]) {
    for (const withBoxes of [false, true]) {
      const rt = makeRuntime();
      if (!withBv) rt._bv = null;
      const inner = { x: 11, y: 12 };
      const other = { x: 11, y: 12 };
      const holder = { inner, id: 6, second: other };
      const boxedInner = rt.box(inner);
      const boxedOther = rt.box(other);
      if (!withBoxes) rt._boxes = null;
      const fieldZero = { $b: holder, $o: "inner", $f: 1, $bo: 0 };
      const fieldNonZero = { $b: holder, $o: "second", $f: 1, $bo: 12 };
      const fieldByteShifted = { $b: holder, $o: "inner", $f: 1, $bo: 0, $s: 1 };

      assert.equal(rt.ptr_eq(boxedInner, fieldZero), true);
      assert.equal(rt.ptr_eq(fieldZero, boxedInner), true);
      assert.equal(rt.ptr_eq(boxedOther, fieldNonZero), true);
      assert.equal(rt.ptr_eq(fieldNonZero, boxedOther), true);
      assert.equal(rt.ptr_eq(boxedOther, fieldZero), false);
      assert.equal(rt.ptr_eq(boxedInner, fieldByteShifted), false);
    }
  }
});

test("scalbn/scalbnf/ilogb/ilogbf handle normals, subnormals, signed zero, inf, and extreme exponents", () => {
  const rt = makeRuntime();
  assert.equal(rt.scalbn(3.0, 4), 48.0);
  assert.equal(rt.scalbn(-3.0, 4), -48.0);
  assert.equal(Object.is(rt.scalbn(-0.0, 4), -0.0), true);
  assert.equal(rt.scalbn(1.0, 2147483647), Infinity);
  assert.equal(Object.is(rt.scalbn(1.0, -2147483648), 0.0), true);
  assert.equal(Object.is(rt.scalbn(-1.0, -2147483648), -0.0), true);
  assert.equal(rt.scalbn(5e-324, 1074), 1.0);
  assert.equal(rt.scalbn(Number.MAX_VALUE, -1023), 2 - Math.pow(2, -52));
  assert.equal(rt.scalbn(Number.MAX_VALUE, -2097), 1e-323);
  assert.equal(Number.isNaN(rt.scalbn(NaN, 100)), true);
  // Zero double-rounding on normal -> subnormal boundary
  assert.equal(rt.scalbn(1.5, -1074), 1e-323);
  assert.equal(rt.scalbn(2.5, -1074), 1e-323);

  assert.equal(rt.scalbnf(3.0, 4), 48.0);
  assert.equal(Object.is(rt.scalbnf(-0.0, 4), -0.0), true);
  assert.equal(rt.scalbnf(Math.fround(3.4028235e38), 1), Infinity);
  assert.equal(Object.is(rt.scalbnf(Math.fround(1.4012985e-45), -1), 0.0), true);
  assert.equal(Object.is(rt.scalbnf(Math.fround(-1.4012985e-45), -1), -0.0), true);

  assert.equal(rt.ilogb(1.0), 0);
  assert.equal(rt.ilogb(-32.0), 5);
  assert.equal(rt.ilogb(0.5), -1);
  assert.equal(rt.ilogb(5e-324), -1074);
  assert.equal(rt.ilogb(2.225073858507201e-308), -1023);
  assert.equal(rt.ilogb(Infinity), 2147483647);
  assert.equal(rt.ilogb(-Infinity), 2147483647);
  assert.equal(rt.ilogb(0.0), -2147483648);
  assert.equal(rt.ilogbf(Math.fround(1.4012985e-45)), -149);
  assert.equal(rt.ilogbf(Math.fround(32.0)), 5);
});

test("bounded slice_index_of_u8, bstr_slice_index_of, bstr_slice_contains, and bstr_find*/bstr_rfind*", () => {
  const NF = 4294967295;
  for (const polluteProto of [false, true]) {
    const context = vm.createContext({ console });
    if (polluteProto) {
      vm.runInContext(
        "Object.prototype.x = 123; Object.prototype[0] = 999; Object.prototype.length = 777; Object.prototype.BYTES_PER_ELEMENT = 1;",
        context,
      );
    }
    vm.runInContext(source, context);
    const rt = context.__rt;

    // 1. slice_index_of_u8: empty dangling pointer safety
    assert.equal(rt.slice_index_of_u8(1, 0, 0, 65), -1);
    assert.equal(rt.slice_index_of_u8(null, 0, 0, 65), -1);
    assert.equal(rt.slice_index_of_u8(undefined, 0, -1, 65), -1);

    // 2. slice_index_of_u8: Uint8Array & plain JS Array across short (<=64), suffix (>64), interior (>64)
    const makeU8 = (s) => new Uint8Array([...s].map((c) => c.charCodeAt(0)));
    const makeArr = (s) => [...s].map((c) => c.charCodeAt(0));
    for (const mk of [makeU8, makeArr]) {
      const buf = mk("z".repeat(10) + "a".repeat(30) + "x" + "a".repeat(50) + "y" + "a".repeat(30) + "q");
      // Short slice (len <= 64): hits & misses strictly within [off, off + len)
      assert.equal(rt.slice_index_of_u8(buf, 10, 31, 120), 30); // 'x' at index 40
      assert.equal(rt.slice_index_of_u8(buf, 10, 30, 120), -1); // 'x' is at off + len
      assert.equal(rt.slice_index_of_u8(buf, 10, 30, 122), -1); // 'z' is before off
      // Long interior slice (len > 64, off + len < buf.length)
      assert.equal(rt.slice_index_of_u8(buf, 10, 82, 121), 81); // 'y' at index 91
      assert.equal(rt.slice_index_of_u8(buf, 10, 81, 121), -1); // 'y' is at off + len
      assert.equal(rt.slice_index_of_u8(buf, 10, 81, 113), -1); // 'q' is past end
      assert.equal(rt.slice_index_of_u8(buf, 10, 81, 122), -1); // 'z' is before off
      // Long suffix slice (len > 64, off + len === buf.length)
      assert.equal(rt.slice_index_of_u8(buf, 10, buf.length - 10, 113), buf.length - 11);
      assert.equal(rt.slice_index_of_u8(buf, 10, buf.length - 10, 122), -1);
    }

    // 3. Deterministic bounded-scan proof on JS Array (throwing getters outside [off, off + len))
    for (const len of [16, 80]) {
      const off = 5;
      const guarded = new Array(off + len + 10).fill(97);
      for (let i = 0; i < off; i++) {
        Object.defineProperty(guarded, i, {
          get() {
            throw new Error(`read before slice at ${i}`);
          },
        });
      }
      for (let i = off + len; i < guarded.length; i++) {
        Object.defineProperty(guarded, i, {
          get() {
            throw new Error(`read past slice at ${i}`);
          },
        });
      }
      assert.equal(rt.slice_index_of_u8(guarded, off, len, 120), -1);
      guarded[off + len - 1] = 120;
      assert.equal(rt.slice_index_of_u8(guarded, off, len, 120), len - 1);
    }

    // 4. Deterministic bounded-scan proof on Uint8Array (short & interior never call full-buf indexOf)
    const trackedU8 = new Uint8Array(256).fill(97);
    trackedU8[250] = 120;
    let subarrayArgs = null;
    trackedU8.indexOf = () => {
      throw new Error("unbounded indexOf on full Uint8Array");
    };
    const origSubarray = trackedU8.subarray.bind(trackedU8);
    trackedU8.subarray = (a, b) => {
      subarrayArgs = [a, b];
      return origSubarray(a, b);
    };
    assert.equal(rt.slice_index_of_u8(trackedU8, 10, 20, 120), -1);
    assert.equal(subarrayArgs, null, "len <= 64 must not allocate subarray");
    assert.equal(rt.slice_index_of_u8(trackedU8, 10, 100, 120), -1);
    assert.deepEqual(subarrayArgs, [10, 110], "len > 64 interior must bound via subarray(off, off+len)");
    trackedU8[80] = 120;
    assert.equal(rt.slice_index_of_u8(trackedU8, 10, 100, 120), 70);

    // 5. bstr_slice_index_of & bstr_slice_contains
    const bstr = "z".repeat(10) + "a".repeat(30) + "x" + "a".repeat(50) + "y" + "a".repeat(30) + "q";
    assert.equal(rt.bstr_slice_index_of(bstr, 0, 0, 122), -1);
    assert.equal(rt.bstr_slice_contains(bstr, 0, 0, 122), false);
    assert.equal(rt.bstr_slice_index_of(bstr, 10, 31, 120), 30);
    assert.equal(rt.bstr_slice_contains(bstr, 10, 31, 120), true);
    assert.equal(rt.bstr_slice_index_of(bstr, 10, 30, 120), -1);
    assert.equal(rt.bstr_slice_contains(bstr, 10, 30, 120), false);
    assert.equal(rt.bstr_slice_index_of(bstr, 10, 82, 121), 81);
    assert.equal(rt.bstr_slice_index_of(bstr, 10, 81, 121), -1);
    assert.equal(rt.bstr_slice_index_of(bstr, 10, bstr.length - 10, 113), bstr.length - 11);
    assert.equal(rt.bstr_slice_contains(bstr, 10, bstr.length - 10, 122), false);

    // 6. bstr_find_char, bstr_rfind_char, bstr_find_str, bstr_rfind_str
    const eacute = "\xc3\xa9"; // U+00E9 in UTF-8 byte-string form
    const crab = "\xf0\x9f\xa6\x80"; // U+1F980 in UTF-8 byte-string form
    const hay = "ab" + eacute + "x" + "m".repeat(80) + "ab" + crab + "y";
    assert.equal(rt.bstr_find_char(hay, 0, 4, 120), NF); // 'x' at 4
    assert.equal(rt.bstr_find_char(hay, 0, 5, 120), 4);
    assert.equal(rt.bstr_find_char(hay, 5, hay.length - 1, 121), NF); // 'y' at hay.length - 1
    assert.equal(rt.bstr_find_char(hay, 5, hay.length, 121), hay.length - 1);
    assert.equal(rt.bstr_find_char(hay, 0, 3, 0xe9), NF); // straddling end
    assert.equal(rt.bstr_find_char(hay, 0, 4, 0xe9), 2);
    assert.equal(rt.bstr_find_char(hay, 3, hay.length, 0xe9), NF); // straddling start
    assert.equal(rt.bstr_find_char(hay, 5, hay.length - 2, 0x1f980), NF); // straddling end
    assert.equal(rt.bstr_find_char(hay, 5, hay.length - 1, 0x1f980), 87);
    assert.equal(rt.bstr_find_char(hay, 10, 5, 109), NF); // start > end
    assert.equal(rt.bstr_find_char(hay, 0, hay.length + 1, 97), NF); // end > length

    assert.equal(rt.bstr_rfind_char(hay, 5, hay.length, 120), NF); // 'x' before start
    assert.equal(rt.bstr_rfind_char(hay, 4, hay.length, 120), 4);
    assert.equal(rt.bstr_rfind_char(hay, 0, 4, 120), NF);
    assert.equal(rt.bstr_rfind_char(hay, 0, 5, 120), 4);
    assert.equal(rt.bstr_rfind_char(hay, 3, hay.length, 0xe9), NF);
    assert.equal(rt.bstr_rfind_char(hay, 2, 4, 0xe9), 2);
    assert.equal(rt.bstr_rfind_char(hay, 88, hay.length, 0x1f980), NF); // straddling start
    assert.equal(rt.bstr_rfind_char(hay, 87, hay.length, 0x1f980), 87);
    assert.equal(rt.bstr_rfind_char(hay, 87, 90, 0x1f980), NF); // straddling end

    assert.equal(rt.bstr_find_str(hay, 0, hay.length, ""), NF);
    assert.equal(rt.bstr_rfind_str(hay, 0, hay.length, ""), NF);
    assert.equal(rt.bstr_find_str(hay, 1, 86, "ab"), NF); // straddling both ends
    assert.equal(rt.bstr_find_str(hay, 1, 87, "ab"), 85);
    assert.equal(rt.bstr_rfind_str(hay, 1, 86, "ab"), NF);
    assert.equal(rt.bstr_rfind_str(hay, 0, 86, "ab"), 0);
    assert.equal(rt.bstr_rfind_str(hay, 1, 87, "ab"), 85);
    assert.equal(rt.bstr_find_str(hay, 5, 20, "x"), NF); // 1-byte short miss
    assert.equal(rt.bstr_find_str(hay, 4, 20, "x"), 4); // 1-byte short hit
    assert.equal(rt.bstr_rfind_str(hay, 5, 20, "x"), NF); // 1-byte short backward miss
    assert.equal(rt.bstr_rfind_str(hay, 4, 20, "x"), 4); // 1-byte short backward hit
  }
});

test("pod_view unwrap preserves fat-slice $l, overlap copy unwraps pod_views, byte_sign handles __proto__ & $s, unscale_1_ind handles sparse writes", () => {
  const rt = makeRuntime();

  // 1. Field pod_view unwrap preserves added $l and updated subslice $l.
  {
    const obj = { x: 42 };
    const pI32 = rt.pod_view({ $b: obj, $o: "x" }, (v) => v | 0, (v) => v >>> 0, true, "u32>i32", "i32>u32");
    const sliceI32 = { $b: pI32.$b, $o: pI32.$o, $l: 1 };
    const sliceU32 = rt.pod_view(sliceI32, (v) => v >>> 0, (v) => v | 0, true, "i32>u32", "u32>i32");
    assert.equal(sliceU32.$l, 1);
    assert.equal(sliceU32.$b[sliceU32.$o], 42);
    // Original slot metadata must not be mutated when unwrapping a fat slice.
    assert.equal(pI32.$l, undefined);

    const origFat = { $b: obj, $o: "x", $l: 1 };
    const v1 = rt.pod_view(origFat, (v) => v | 0, (v) => v >>> 0, true, "u32>i32", "i32>u32");
    const sub0 = { $b: v1.$b, $o: 0, $l: 0 };
    const v2 = rt.pod_view(sub0, (v) => v >>> 0, (v) => v | 0, true, "i32>u32", "u32>i32");
    assert.equal(v2.$l, 0);
    assert.equal(origFat.$l, 1);
  }

  // 2. Field unscale_1_ind unwrap preserves fat-slice $l (bool <-> u8 round-trip).
  {
    const obj = { b: true };
    const pU8 = rt.pod_view({ $b: obj, $o: "b" }, (v) => (v ? 1 : 0), (v) => !!v, true, "b2u", "u2b");
    const sliceU8 = { $b: pU8.$b, $o: pU8.$o, $l: 1 };
    const sliceBool = rt.unscale_1_ind(sliceU8, () => false, (v) => !!v, (v) => (v ? 1 : 0), 1);
    assert.equal(sliceBool.$l, 1);
    assert.equal(sliceBool.$b[sliceBool.$o], true);
  }

  // 3. Overlapping rt.copy(dst, src, count) across two pod_views over the same underlying buffer.
  {
    const arr = new Uint32Array([1, 2, 3, 4]);
    const src = rt.pod_view({ $b: arr, $o: 0 }, (v) => v | 0, (v) => v >>> 0, true, "u32>i32", "i32>u32");
    const dst = rt.pod_view({ $b: arr, $o: 1 }, (v) => v | 0, (v) => v >>> 0, true, "u32>i32", "i32>u32");
    rt.copy(dst, src, 3);
    assert.deepEqual(Array.from(arr), [1, 1, 2, 3]);
    rt.copy(src, dst, 3);
    assert.deepEqual(Array.from(arr), [1, 2, 3, 3]);
  }

  // 4. byte_sign field Proxy handles __proto__ key safely under polluted VM Object.prototype.
  {
    const ctx = vm.createContext({ crypto: globalThis.crypto, console });
    vm.runInContext(source, ctx);
    const res = vm.runInContext(
      `(() => {
        Object.prototype.x = 123;
        try {
          const obj = {};
          Object.defineProperty(obj, "__proto__", { value: 255, writable: true, enumerable: true, configurable: true });
          const view = __rt.byte_sign({ $b: obj, $o: "__proto__" }, true);
          const before = view.$b[view.$o];
          Object.defineProperty(view.$b, view.$o, { value: -2, writable: true, enumerable: true, configurable: true });
          const after = Object.getOwnPropertyDescriptor(obj, "__proto__").value;
          return [before, after];
        } finally {
          delete Object.prototype.x;
        }
      })()`,
      ctx,
    );
    assert.deepEqual(Array.from(res), [-1, 254]);
  }

  // 5. byte_sign preserves scaled ($s !== undefined) pointers intact and flips scale_scalar views.
  {
    const u32 = new Uint32Array([0x040302ff]);
    const scaled = rt.scale({ $b: u32, $o: 0 }, 4);
    assert.equal(scaled.$s, 4);
    const untouched = rt.byte_sign(scaled, true);
    assert.equal(untouched.$s, 4);
    assert.equal(untouched.$b, u32);

    const scaledScalar = rt.scale_scalar({ $b: u32, $o: 0 }, 4, "u32", false);
    const signedView = rt.byte_sign(scaledScalar, true);
    assert.equal(signedView.$b[signedView.$o], -1);
  }

  // 6. unscale_1_ind detects sparse non-zero byte writes beyond index 0/last on raw heap buffers
  //    and keeps bool (`tag === 1`) byte-backed over both `alloc` and `alloc_zeroed`.
  {
    const p = rt.alloc(4, 1);
    p.$b[1] = 1;
    const bp = rt.unscale_1_ind(p, () => false, (v) => !!v, (v) => (v ? 1 : 0), 1);
    assert.strictEqual(bp.$b[1], true);
    bp.$b[2] = true;
    assert.strictEqual(p.$b[2], 1);

    const pz = rt.alloc_zeroed(4, 1);
    const bpz = rt.unscale_1_ind(pz, () => false, (v) => !!v, (v) => (v ? 1 : 0), 1);
    bpz.$b[1] = true;
    assert.strictEqual(pz.$b[1], 1);
    assert.strictEqual(bpz.$b[1], true);
  }

  // 7. pod_view preserves both $pr and $l on field and general slots.
  {
    const holder = { a: 7 };
    const parent = { $b: [holder], $o: 0 };
    const fieldPtr = { $b: holder, $o: "a", $pr: parent, $l: 1 };
    const vField = rt.pod_view(fieldPtr, (v) => v | 0, (v) => v >>> 0, true);
    assert.strictEqual(vField.$l, 1);
    assert.strictEqual(vField.$pr, fieldPtr);

    const arr = [10, 20];
    const arrPtr = { $b: arr, $o: 0, $pr: parent, $l: 2 };
    const vArr = rt.pod_view(arrPtr, (v) => v | 0, (v) => v >>> 0, true);
    assert.strictEqual(vArr.$l, 2);
    assert.strictEqual(vArr.$pr, parent);
  }

  // 8. pod_view over scaled ($s !== undefined) TypedArray bytes aliases live; non-scalar fails closed.
  {
    const u32 = new Uint32Array([0x00010001]);
    const scaled = rt.scale({ $b: u32, $o: 0 }, 4);
    const bView = rt.pod_view(scaled, (v) => v !== 0, (v) => (v ? 1 : 0), true);
    assert.strictEqual(bView.$b[0], true);
    assert.strictEqual(bView.$b[1], false);
    assert.strictEqual(bView.$b[2], true);
    bView.$b[1] = true;
    assert.strictEqual(u32[0], 0x00010101);

    const nonScalar = [{ a: 1 }];
    const scaledNs = rt.scale({ $b: nonScalar, $o: 0 }, 4);
    const badView = rt.pod_view(scaledNs, (v) => v !== 0, (v) => (v ? 1 : 0), true);
    assert.throws(() => badView.$b[0], /cannot view 4-byte non-scalar elements as a byte slice/);
    assert.throws(() => { badView.$b[0] = true; }, /cannot view 4-byte non-scalar elements as a byte slice/);
  }

  // 9. Overlapping rt.copy across distinct TypedArray views sharing an ArrayBuffer & minimal _bv=null.
  {
    // Same-realm Uint8Array (via rt.alloc) -> Int8Array byte_sign sharing the ArrayBuffer.
    const rawSlot = rt.alloc(4, 1);
    rawSlot.$b[0] = 1; rawSlot.$b[1] = 2; rawSlot.$b[2] = 3; rawSlot.$b[3] = 4;
    const signed = rt.byte_sign(rawSlot, true);
    const signedSrc = { $b: signed.$b, $o: 0 };
    const signedDst = { $b: signed.$b, $o: 1 };
    rt.copy(signedDst, signedSrc, 3);
    assert.deepEqual(Array.from(rawSlot.$b), [1, 1, 2, 3]);

    // Cross-realm Uint8Array through byte_sign Proxy and pod_view overlap copy.
    const raw2 = new Uint8Array([1, 0, 1, 0]);
    const boolSrc = rt.pod_view({ $b: raw2, $o: 0 }, (v) => v !== 0, (v) => (v ? 1 : 0), true);
    const boolDst2 = rt.pod_view({ $b: raw2, $o: 1 }, (v) => v !== 0, (v) => (v ? 1 : 0), true);
    rt.copy(boolDst2, boolSrc, 3);
    assert.deepEqual(Array.from(raw2), [1, 1, 0, 1]);

    // Simulate minimal shim where `_bv === null` while `_sign_view_of` is active.
    const rtMin = makeRuntime();
    rtMin._bv = null;
    const raw3Slot = rtMin.alloc(4, 1);
    raw3Slot.$b[0] = 10; raw3Slot.$b[1] = 20; raw3Slot.$b[2] = 30; raw3Slot.$b[3] = 40;
    const s3 = rtMin.byte_sign(raw3Slot, true);
    rtMin.copy({ $b: s3.$b, $o: 1 }, { $b: raw3Slot.$b, $o: 0 }, 3);
    assert.deepEqual(Array.from(raw3Slot.$b), [10, 10, 20, 30]);
  }

  // 10. pod_view 2-arg ($v, $wb) live write-back Proxy propagates rt.overwrite & field writes.
  {
    const box = rt.box(0);
    const view = rt.pod_view(
      box,
      (v, wb) => {
        if (v === undefined) return undefined;
        const o = v === 0 ? { TAG: 0 } : { TAG: 1, _0: v };
        return new Proxy(o, {
          set(t, k, x) {
            t[k] = x;
            if (t.TAG === 0 || (Object.prototype.hasOwnProperty.call(t, "_0") && t._0 !== undefined)) {
              wb(t);
            }
            return true;
          },
          deleteProperty(t, k) {
            Reflect.deleteProperty(t, k);
            if (t.TAG === 0 || (Object.prototype.hasOwnProperty.call(t, "_0") && t._0 !== undefined)) {
              wb(t);
            }
            return true;
          },
        });
      },
      (v) => (v.TAG === 0 ? 0 : v._0),
      true,
    );
    rt.overwrite(view.$b[view.$o], { TAG: 1, _0: 1234 });
    assert.strictEqual(box.$b[0], 1234);
    rt.overwrite(view.$b[view.$o], { TAG: 0 });
    assert.strictEqual(box.$b[0], 0);
  }
});

test("bool <-> u8/i8 pod_view and untyped copy/swap preserve non-0/1 bytes and strict JS booleans", () => {
  const rt = makeRuntime();
  const rdBool = (v) => (v === undefined ? undefined : !!v);
  const wrBool = (v) => (v === undefined ? undefined : v ? 1 : 0);

  // Helper replicating `core::ptr::swap::<bool>(x, y)`:
  // `let mut tmp = MaybeUninit::<bool>::uninit(); copy_nonoverlapping(x, tmp, 1); copy(y, x, 1); copy_nonoverlapping(tmp, y, 1);`
  const swapBool = (x, y) => {
    const tmp = rt.box(undefined);
    rt.copy_nonoverlapping(tmp, x, 1);
    rt.copy(x, y, 1);
    rt.copy_nonoverlapping(y, tmp, 1);
  };

  // 1. Boxed u8 locals (`5` & `6`, and `0` & `1`) swapped via `unscale_1_ind(..., 1)` (`"u2b"`).
  {
    const a = rt.box(5);
    const b = rt.box(6);
    const pa = rt.unscale_1_ind(a, () => false, rdBool, wrBool, 1);
    const pb = rt.unscale_1_ind(b, () => false, rdBool, wrBool, 1);
    swapBool(pa, pb);
    assert.strictEqual(a.$b[0], 6);
    assert.strictEqual(b.$b[0], 5);

    const z = rt.box(0);
    const o = rt.box(1);
    const pz = rt.unscale_1_ind(z, () => false, rdBool, wrBool, 1);
    const po = rt.unscale_1_ind(o, () => false, rdBool, wrBool, 1);
    swapBool(pz, po);
    assert.strictEqual(z.$b[0], 1);
    assert.strictEqual(o.$b[0], 0);
  }

  // 2. Genuine `bool` copy: `0`/`1` bytes yield strict JS `false`/`true`, and `true`/`false` write `1`/`0`.
  {
    const u1 = rt.box(1);
    const u0 = rt.box(0);
    const bTrue = rt.box(false);
    const bFalse = rt.box(true);
    rt.copy_nonoverlapping(bTrue, rt.unscale_1_ind(u1, () => false, rdBool, wrBool, 1), 1);
    rt.copy_nonoverlapping(bFalse, rt.unscale_1_ind(u0, () => false, rdBool, wrBool, 1), 1);
    assert.strictEqual(bTrue.$b[0], true);
    assert.strictEqual(bFalse.$b[0], false);

    const dstU8 = rt.box(99);
    const dstBool = rt.unscale_1_ind(dstU8, () => false, rdBool, wrBool, 1);
    rt.copy_nonoverlapping(dstBool, bTrue, 1);
    assert.strictEqual(dstU8.$b[0], 1);
    rt.copy_nonoverlapping(dstBool, bFalse, 1);
    assert.strictEqual(dstU8.$b[0], 0);
  }

  // 3. Boxed i8 locals (`-5` & `127`, `-128` & `0`) via `"i2b"` / `"b2i"`, plus unwrap round-trip.
  {
    const a = rt.box(-5);
    const b = rt.box(127);
    const pa = rt.pod_view(a, rdBool, wrBool, true, "i2b", "b2i");
    const pb = rt.pod_view(b, rdBool, wrBool, true, "i2b", "b2i");
    swapBool(pa, pb);
    assert.strictEqual(a.$b[0], 127);
    assert.strictEqual(b.$b[0], -5);
    const unwrapped = rt.pod_view(pb, wrBool, rdBool, true, "b2i", "i2b");
    assert.strictEqual(unwrapped.$b, b.$b);
    assert.strictEqual(unwrapped.$b[unwrapped.$o], -5);

    const c = rt.box(-128);
    const d = rt.box(0);
    swapBool(
      rt.pod_view(c, rdBool, wrBool, true, "i2b", "b2i"),
      rt.pod_view(d, rdBool, wrBool, true, "i2b", "b2i"),
    );
    assert.strictEqual(c.$b[0], 0);
    assert.strictEqual(d.$b[0], -128);
  }

  // 4. Cross-sign `i8` (`-5`) <-> `u8` (`250`) swap through `*mut bool` preserves raw bit patterns.
  {
    const s = rt.box(-5);
    const u = rt.box(250);
    swapBool(
      rt.pod_view(s, rdBool, wrBool, true, "i2b", "b2i"),
      rt.unscale_1_ind(u, () => false, rdBool, wrBool, 1),
    );
    assert.strictEqual(s.$b[0], -6);
    assert.strictEqual(u.$b[0], 251);
  }

  // 5. `Uint8Array` and `Int8Array` bulk & overlapping copies through `"u2b"` / `"i2b"`.
  {
    const u8 = new Uint8Array([5, 6, 0, 1, 255]);
    const p0 = rt.unscale_1_ind({ $b: u8, $o: 0 }, () => false, rdBool, wrBool, 1);
    const p1 = rt.unscale_1_ind({ $b: u8, $o: 1 }, () => false, rdBool, wrBool, 1);
    swapBool(p0, p1);
    assert.deepEqual(Array.from(u8), [6, 5, 0, 1, 255]);
    rt.copy(p1, p0, 4);
    assert.deepEqual(Array.from(u8), [6, 6, 5, 0, 1]);

    const i8 = new Int8Array([-5, 6, 0, 1, -128]);
    const ip0 = rt.pod_view({ $b: i8, $o: 0 }, rdBool, wrBool, true, "i2b", "b2i");
    const ip1 = rt.pod_view({ $b: i8, $o: 1 }, rdBool, wrBool, true, "i2b", "b2i");
    swapBool(ip0, ip1);
    assert.deepEqual(Array.from(i8), [6, -5, 0, 1, -128]);
    rt.copy(ip0, ip1, 4);
    assert.deepEqual(Array.from(i8), [-5, 0, 1, -128, -128]);
  }

  // 6. `MaybeUninit<bool>` round-trip via `"b2u"` and `"b2i"` views.
  {
    const tmp = rt.box(undefined);
    const asU8 = rt.pod_view(tmp, wrBool, rdBool, true, "b2u", "u2b");
    const asI8 = rt.pod_view(tmp, wrBool, rdBool, true, "b2i", "i2b");
    asU8.$b[asU8.$o] = 251;
    assert.strictEqual(asU8.$b[asU8.$o], 251);
    assert.strictEqual(asI8.$b[asI8.$o], -5);
    asU8.$b[asU8.$o] = 1;
    assert.strictEqual(tmp.$b[0], true);
    asI8.$b[asI8.$o] = 0;
    assert.strictEqual(tmp.$b[0], false);
    asU8.$b[asU8.$o] = undefined;
    assert.strictEqual(tmp.$b[0], undefined);
  }

  // 7. Struct field slots (including `__proto__`) and scaled `Uint32Array` bytes.
  {
    const obj = { a: 5, b: 6 };
    const fa = rt.unscale_1_ind({ $b: obj, $o: "a", $f: 1 }, () => false, rdBool, wrBool, 1);
    const fb = rt.unscale_1_ind({ $b: obj, $o: "b", $f: 1 }, () => false, rdBool, wrBool, 1);
    swapBool(fa, fb);
    assert.strictEqual(obj.a, 6);
    assert.strictEqual(obj.b, 5);

    const u32 = new Uint32Array([0x05060100]);
    const scaled = rt.scale({ $b: u32, $o: 0 }, 4);
    const bv = rt.unscale_1_ind(scaled, () => false, rdBool, wrBool, 1);
    assert.strictEqual(bv.$b[0], false);
    assert.strictEqual(bv.$b[1], true);
    swapBool({ $b: bv.$b, $o: 2 }, { $b: bv.$b, $o: 3 });
    assert.strictEqual(u32[0], 0x06050100);

    // Read-only `"u2b"` view must still reject writes.
    const ro = rt.pod_view(rt.box(5), rdBool, null, true, "u2b", "b2u");
    assert.strictEqual(ro.$b[0], 5);
    assert.throws(() => { ro.$b[0] = true; }, /read-only POD pointer view/);
  }

  // 8. World-2 linear <-> World-1 straddling bool copies (`es === -1`).
  {
    const w2p = rt.w2_alloc(8, 1);
    rt._w2_u8[w2p & 0x7fffffff] = 5;
    rt._w2_u8[(w2p + 1) & 0x7fffffff] = 6;
    rt._w2_u8[(w2p + 2) & 0x7fffffff] = 0;
    rt._w2_u8[(w2p + 3) & 0x7fffffff] = 1;
    rt._w2_u8[(w2p + 4) & 0x7fffffff] = 251;

    // W2 -> W1 MaybeUninit<bool> -> W2 swap preserves `5` and `6`.
    const tmp = rt.box(undefined);
    rt.copy_nonoverlapping(tmp, w2p, 1, undefined, undefined, -1);
    rt.copy(w2p, (w2p + 1) >>> 0, 1, undefined, undefined, -1);
    rt.copy_nonoverlapping((w2p + 1) >>> 0, tmp, 1, undefined, undefined, -1);
    assert.strictEqual(rt._w2_u8[w2p & 0x7fffffff], 6);
    assert.strictEqual(rt._w2_u8[(w2p + 1) & 0x7fffffff], 5);

    // W2 (`0`, `1`) -> W1 `bool` array yields strict JS `false` and `true`.
    const bools = [true, false];
    rt.copy_nonoverlapping({ $b: bools, $o: 0 }, (w2p + 2) >>> 0, 2, undefined, undefined, -1);
    assert.strictEqual(bools[0], false);
    assert.strictEqual(bools[1], true);

    // W2 (`251`) -> W1 `"i2b"` view preserves `-5`, and W1 field `{ flag: true }` -> W2 writes `1`.
    const ib = rt.box(0);
    const iView = rt.pod_view(ib, rdBool, wrBool, true, "i2b", "b2i");
    rt.copy_nonoverlapping(iView, (w2p + 4) >>> 0, 1, undefined, undefined, -1);
    assert.strictEqual(ib.$b[0], -5);
    const holder = { flag: true };
    rt.copy_nonoverlapping((w2p + 5) >>> 0, { $b: holder, $o: "flag" }, 1, undefined, undefined, -1);
    assert.strictEqual(rt._w2_u8[(w2p + 5) & 0x7fffffff], 1);
    rt.copy_nonoverlapping({ $b: holder, $o: "flag" }, (w2p + 2) >>> 0, 1, undefined, undefined, -1);
    assert.strictEqual(holder.flag, false);
    rt.w2_dealloc(w2p, 8, 1);
  }
});

test("bstr_to_lowercase and bstr_to_uppercase preserve exact Unicode parity with zero-alloc ASCII fast path", () => {
  const makeCtxRuntime = (withBuffer) => {
    const globals = {
      crypto: globalThis.crypto,
      console,
      TextEncoder,
      TextDecoder,
    };
    if (withBuffer) globals.Buffer = Buffer;
    const context = vm.createContext(globals);
    vm.runInContext(source, context);
    return context.__rt;
  };

  for (const withBuffer of [true, false]) {
    const rt = makeCtxRuntime(withBuffer);
    const enc = (s) => rt.bstr_in(s);
    const dec = (s) => rt.bstr_out(s);

    // Empty and boundary ASCII code units (`@` = 64, `A` = 65, `Z` = 90, `[` = 91, `` ` `` = 96, `a` = 97, `z` = 122, `{` = 123).
    assert.strictEqual(rt.bstr_to_lowercase(""), "");
    assert.strictEqual(rt.bstr_to_uppercase(""), "");

    const alreadyLower = [
      "a",
      "ab",
      "abc",
      "abcd",
      "alice",
      "engineering",
      "@`{\x00\x7f0123456789!#$%",
      "alice.smith@example.com",
      "a".repeat(32),
      "a".repeat(100),
    ];
    for (const s of alreadyLower) {
      assert.strictEqual(rt.bstr_to_lowercase(s), s);
    }

    const alreadyUpper = [
      "A",
      "AB",
      "ABC",
      "ABCD",
      "ALICE",
      "ENGINEERING",
      "@[{\x00\x7f0123456789!#$%",
      "ALICE.SMITH@EXAMPLE.COM",
      "A".repeat(32),
      "A".repeat(100),
    ];
    for (const s of alreadyUpper) {
      assert.strictEqual(rt.bstr_to_uppercase(s), s);
    }

    // ASCII mixed-case across tail lengths (0..3 mod 4), boundary length 32, and >32 SIMD path.
    const asciiMixed = [
      ["A", "a", "A"],
      ["z", "z", "Z"],
      ["@AZ[", "@az[", "@AZ["],
      ["`az{", "`az{", "`AZ{"],
      ["Alice", "alice", "ALICE"],
      ["helloWorld", "helloworld", "HELLOWORLD"],
      ["a".repeat(14) + "Z", "a".repeat(14) + "z", "A".repeat(14) + "Z"],
      ["a".repeat(15) + "Z", "a".repeat(15) + "z", "A".repeat(15) + "Z"],
      ["A".repeat(15) + "z", "a".repeat(15) + "z", "A".repeat(15) + "Z"],
      ["a".repeat(16) + "Z", "a".repeat(16) + "z", "A".repeat(16) + "Z"],
      ["alice.Smith@Example.com", "alice.smith@example.com", "ALICE.SMITH@EXAMPLE.COM"],
      ["a".repeat(31) + "Z", "a".repeat(31) + "z", "A".repeat(31) + "Z"],
      ["A".repeat(31) + "z", "a".repeat(31) + "z", "A".repeat(31) + "Z"],
      ["a".repeat(40) + "Z", "a".repeat(40) + "z", "A".repeat(40) + "Z"],
      ["A".repeat(40) + "z", "a".repeat(40) + "z", "A".repeat(40) + "Z"],
    ];
    for (const [input, expLower, expUpper] of asciiMixed) {
      assert.strictEqual(rt.bstr_to_lowercase(input), expLower);
      assert.strictEqual(rt.bstr_to_uppercase(input), expUpper);
    }

    // Non-ASCII UTF-8 byte strings (at index 0, middle, end, after ASCII uppercase/lowercase, and >32).
    const unicodeCases = [
      ["İ", "i\u0307", "İ"],
      ["İstanbul", "i\u0307stanbul", "İSTANBUL"],
      ["Σ", "σ", "Σ"],
      ["ΟΔΥΣΣΕΥΣ", "οδυσσευς", "ΟΔΥΣΣΕΥΣ"],
      ["ẞ", "ß", "ẞ"],
      ["ß", "ß", "SS"],
      ["straße", "straße", "STRASSE"],
      ["É", "é", "É"],
      ["ﬁ", "ﬁ", "FI"],
      ["🚀Hello", "🚀hello", "🚀HELLO"],
      ["a😀Z", "a😀z", "A😀Z"],
      ["A" + "a".repeat(10) + "É", "a".repeat(11) + "é", "A".repeat(11) + "É"],
      ["a".repeat(10) + "É" + "Z", "a".repeat(10) + "éz", "A".repeat(10) + "ÉZ"],
      ["a".repeat(14) + "É", "a".repeat(14) + "é", "A".repeat(14) + "É"],
      ["A" + "a".repeat(14) + "É", "a".repeat(15) + "é", "A".repeat(15) + "É"],
      ["a".repeat(16) + "É", "a".repeat(16) + "é", "A".repeat(16) + "É"],
      ["a".repeat(40) + "É", "a".repeat(40) + "é", "A".repeat(40) + "É"],
      ["A".repeat(40) + "é", "a".repeat(40) + "é", "A".repeat(40) + "É"],
    ];
    for (const [input, expLower, expUpper] of unicodeCases) {
      const b = enc(input);
      assert.strictEqual(
        dec(rt.bstr_to_lowercase(b)),
        expLower,
        `lowercase mismatch (withBuffer=${withBuffer}) for ${JSON.stringify(input)}`,
      );
      assert.strictEqual(
        dec(rt.bstr_to_uppercase(b)),
        expUpper,
        `uppercase mismatch (withBuffer=${withBuffer}) for ${JSON.stringify(input)}`,
      );
    }
  }
});

test("f64_display_str and f32_display_str return raw Rust Display strings matching native_*_to_string", () => {
  const rt = makeRuntime();
  const f64Cases = [
    [NaN, "NaN"],
    [Infinity, "inf"],
    [-Infinity, "-inf"],
    [-0, "-0"],
    [0, "0"],
    [42, "42"],
    [-12345, "-12345"],
    [0.5, "0.5"],
    [-123.456, "-123.456"],
    [1e-6, "0.000001"],
    [1e-7, "0.0000001"],
    [1e20, "100000000000000000000"],
    [1e21, "1000000000000000000000"],
    // Exact binary64 decimal midpoint where JS rounds to even ("...12") and Rust rounds up ("...13").
    [1.00000762939453125, "1.0000076293945313"],
    [-1.00000762939453125, "-1.0000076293945313"],
    // Odd final digit >= 16 chars takes fast path and matches Rust Display.
    [0.12345678901234567, "0.12345678901234566"],
    [1 / 3, "0.3333333333333333"],
    [Number.MIN_VALUE, "0." + "0".repeat(323) + "5"],
  ];
  for (const [val, expected] of f64Cases) {
    const raw = rt.f64_display_str(val);
    assert.strictEqual(typeof raw, "string");
    assert.strictEqual(raw, expected, `f64_display_str(${val})`);
    const wrapped = rt.native_f64_to_string(val);
    assert.strictEqual(wrapped.text, expected);
    assert.strictEqual(wrapped.cap, expected.length);
    assert.strictEqual(wrapped.len, expected.length);
  }

  const f32Cases = [
    [NaN, "NaN"],
    [Infinity, "inf"],
    [-Infinity, "-inf"],
    [-0, "-0"],
    [0, "0"],
    [16777216, "16777216"],
    [Math.fround(0.1), "0.1"],
    [Math.fround(1 / 3), "0.33333334"],
    [Math.fround(-12.25), "-12.25"],
    [Math.fround(1e-7), "0.0000001"],
  ];
  for (const [val, expected] of f32Cases) {
    const raw = rt.f32_display_str(val);
    assert.strictEqual(typeof raw, "string");
    assert.strictEqual(raw, expected, `f32_display_str(${val})`);
    const wrapped = rt.native_f32_to_string(val);
    assert.strictEqual(wrapped.text, expected);
    assert.strictEqual(wrapped.cap, expected.length);
    assert.strictEqual(wrapped.len, expected.length);
  }
});

test("short bstr_bytes uses 8-slot source ring without WeakMap.set while long strings retain WeakMap", () => {
  const jobs = [];
  let wmSets = 0;
  class SpyWeakMap extends WeakMap {
    set(k, v) {
      wmSets += 1;
      return super.set(k, v);
    }
  }
  const ctx = vm.createContext({
    console,
    Uint8Array,
    WeakMap: SpyWeakMap,
    queueMicrotask: (fn) => jobs.push(fn),
  });
  vm.runInContext(source, ctx);
  const rt = ctx.__rt;

  let unitCalls = 0;
  const origUnits = rt._bstr_units;
  rt._bstr_units = (...args) => {
    unitCalls += 1;
    return origUnits(...args);
  };

  // 1. Short (<= 64B) strings never invoke WeakMap.set; all 8 ring entries hit zero-copy bstr_of.
  wmSets = 0;
  const recent = [];
  for (let i = 0; i < 8; i++) {
    const s = `ring_entry_${i}_${"a".repeat(i * 6)}`;
    recent.push([s, rt.bstr_bytes(s)]);
  }
  assert.equal(wmSets, 0, "short bstr_bytes must not insert into WeakMap");
  for (const [s, rec] of recent) {
    assert.equal(rt.bstr_of(rec.$b, 0, rec.$l), s);
    assert.equal(rt.bstr_of(rec.$b, 5, 5), "entry");
  }
  assert.equal(unitCalls, 0, "all 8 short ring entries must hit bstr_of without _bstr_units");

  // 2. Evicting past 8 short strings still stays WeakMap-free and falls back cleanly to _bstr_units
  //    while preserving memo.map record identity within the same microtask turn.
  const oldest = recent[0];
  for (let i = 8; i < 16; i++) {
    rt.bstr_bytes(`ring_evict_${i}`);
  }
  assert.equal(wmSets, 0, "short bstr_bytes past ring size must still avoid WeakMap.set");
  const roundtrip = rt.bstr_of(oldest[1].$b, 0, oldest[1].$l);
  assert.equal(roundtrip, oldest[0]);
  assert.ok(unitCalls > 0, "evicted short buffer falls back to _bstr_units");
  assert.equal(rt.bstr_bytes(roundtrip), oldest[1], "memo.map preserves identical record within turn");

  // 3. Long (> 64B) strings still register in _bstr_src WeakMap so subslices survive unwind.
  const longDoc = "L".repeat(80) + "_tail";
  const longRec = rt.bstr_bytes(longDoc);
  assert.equal(wmSets, 1, "long bstr_bytes registers in _bstr_src WeakMap");
  assert.equal(jobs.length, 1);
  jobs.shift()(); // unwind clears short ring & memo.map
  unitCalls = 0;
  assert.equal(rt.bstr_of(longRec.$b, 0, longRec.$l), longDoc);
  assert.equal(unitCalls, 0, "long string survives unwind via _bstr_src WeakMap");
});

test("nv_zeroed_arr_p, nv_zeroed_arr, and arr_repeat fill dense own slots across small and >4096 lengths", () => {
  const ctx = vm.createContext({
    crypto: globalThis.crypto,
    console,
  });
  vm.runInContext(source, ctx);
  const rt = ctx.__rt;

  // Pollute the realm's Object.prototype at both low and high indices to ensure no holes leak.
  vm.runInContext(
    "Object.prototype[0] = 'POISON'; Object.prototype[4096] = 'POISON'; Object.prototype[9999] = 'POISON';",
    ctx,
  );
  const hasOwn = (arr, i) => Object.prototype.hasOwnProperty.call(arr, i);

  for (const val of [null, 0, undefined]) {
    for (const n of [0, 1, 64, 4096, 4097, 10000]) {
      const vp = rt.nv_zeroed_arr_p(n, 100000, val);
      assert.strictEqual(vp.len, n);
      assert.strictEqual(vp.buf.length, n);
      if (n > 0) {
        assert.strictEqual(hasOwn(vp.buf, 0), true);
        assert.strictEqual(hasOwn(vp.buf, n - 1), true);
        assert.strictEqual(vp.buf[0], val);
        assert.strictEqual(vp.buf[n - 1], val);
        if (n > 4096) {
          assert.strictEqual(hasOwn(vp.buf, 4096), true);
          assert.strictEqual(vp.buf[4096], val);
        }
      }

      const va = rt.nv_zeroed_arr(n, 8, 100000, val);
      assert.strictEqual(va.len, n);
      assert.strictEqual(va.buf.length, n);
      if (n === 0) {
        assert.strictEqual(Object.isFrozen(va.buf), true);
      } else {
        assert.strictEqual(hasOwn(va.buf, 0), true);
        assert.strictEqual(hasOwn(va.buf, n - 1), true);
        assert.strictEqual(va.buf[0], val);
        assert.strictEqual(va.buf[n - 1], val);
      }

      const rep = rt.arr_repeat(n, val);
      assert.strictEqual(rep.length, n);
      if (n > 0) {
        assert.strictEqual(hasOwn(rep, 0), true);
        assert.strictEqual(hasOwn(rep, n - 1), true);
        assert.strictEqual(rep[0], val);
        assert.strictEqual(rep[n - 1], val);
      }
    }
  }

  // Capacity overflow guards still fire before allocating.
  assert.throws(() => rt.nv_zeroed_arr_p(5000, 4999, null), /capacity overflow/);
  assert.throws(() => rt.nv_zeroed_arr(5000, 8, 4999, null), /capacity overflow/);
});

test("overwrite preserves tracked child identity without Proxy traps, and slice_from_parts preserves $s when byte===0", () => {
  const rt = makeRuntime();
  assert.strictEqual(rt._box_child_proxy_guard, true);

  let proxyTraps = 0;
  const hostile = new Proxy({ k: 1 }, {
    get(t, p, r) {
      proxyTraps++;
      return Reflect.get(t, p, r);
    },
  });
  const child = { x: 10, y: 20 };
  const parent = { sub: child, host: hostile };
  rt._track_field(parent, "sub", 0, 16);

  const replacementHost = { k: 2 };
  rt.overwrite(parent, { sub: { x: 99, y: 100 }, host: replacementHost });
  assert.strictEqual(proxyTraps, 0, "overwrite must not invoke get traps on untracked Proxy children");
  assert.strictEqual(parent.sub, child, "tracked child identity must be preserved in place");
  assert.strictEqual(child.x, 99);
  assert.strictEqual(child.y, 100);
  assert.strictEqual(parent.host, replacementHost);

  const scaledBuf = [{ a: 1 }, { a: 2 }];
  const scaledPtr = { $b: scaledBuf, $o: 0, $s: 16 };
  const sl = rt.slice_from_parts(scaledPtr, 2, 0);
  assert.strictEqual(sl.$b, scaledBuf);
  assert.strictEqual(sl.$o, 0);
  assert.strictEqual(sl.$l, 2);
  assert.strictEqual(sl.$s, 16);
});

test("overwrite handles enum variant transitions, container shape mismatches, and revswap child detachment (n02/n03/arrays_in_enums/soa_ops)", () => {
  const rt = makeRuntime();

  // 1. Enum variant switch: Uint8Array([5,6,7,8]) -> PlainObj({ a: 42, b: 99 }) (n02)
  const e1 = { TAG: 0, _0: new Uint8Array([5, 6, 7, 8]) };
  rt._track_field(e1, "_0", 4, 12);
  rt.overwrite(e1, { TAG: 1, _0: { a: 42, b: 99 } });
  assert.strictEqual(e1.TAG, 1);
  assert.strictEqual(ArrayBuffer.isView(e1._0), false);
  assert.strictEqual(e1._0.a, 42);
  assert.strictEqual(e1._0.b, 99);

  // 2. Enum variant switch: Float64Array(2) -> Uint8Array(4) -> Box slot { $b, $o } (n03)
  const e2 = { TAG: 0, _0: new Float64Array([1.5, 2.5]) };
  rt._track_field(e2, "_0", 8, 24);
  rt.overwrite(e2, { TAG: 1, _0: new Uint8Array([10, 20, 30, 40]) });
  assert.strictEqual(e2.TAG, 1);
  assert.ok(e2._0 instanceof Uint8Array);
  assert.deepStrictEqual(Array.from(e2._0), [10, 20, 30, 40]);

  rt._track_field(e2, "_0", 8, 24);
  const boxSlot = { $b: [{ a: 11, b: 12 }], $o: 0 };
  rt.overwrite(e2, { TAG: 2, _0: boxSlot });
  assert.strictEqual(e2.TAG, 2);
  assert.strictEqual(e2._0, boxSlot);
  assert.strictEqual(e2._0.$b[e2._0.$o].a, 11);

  // 3. Array <-> PlainObj shape mismatch across enum variants (arrays_in_enums)
  const e3 = { TAG: "C", _0: [1.0, 2.0], _1: 0.5 };
  rt._track_field(e3, "_0", 8, 32);
  rt.overwrite(e3, { TAG: "R", _0: { lo: [0, 1], hi: [2, 3] } });
  assert.strictEqual(e3.TAG, "R");
  assert.strictEqual(Array.isArray(e3._0), false);
  assert.deepStrictEqual(e3._0.lo, [0, 1]);
  rt._track_field(e3, "_0", 8, 32);
  rt.overwrite(e3, { TAG: "C", _0: [7.0, 8.0], _1: 1.5 });
  assert.strictEqual(e3.TAG, "C");
  assert.strictEqual(Array.isArray(e3._0), true);
  assert.deepStrictEqual(e3._0, [7.0, 8.0]);

  // 4. Two-step revswap where `a.name` is untracked and `b.name` is tracked (soa_ops double-free)
  const bufA = [65, 66];
  const bufB = [67, 68];
  const a = { id: 1, name: { vec: { ptr: { $b: bufA, $o: 0 } } } };
  const b = { id: 2, name: { vec: { ptr: { $b: bufB, $o: 0 } } } };
  rt._track_field(b, "name", 8, 24);
  rt._track_field(b.name, "vec", 0, 16);
  const savedA = { id: 1, name: { vec: { ptr: { $b: bufA, $o: 0 } } } };
  rt.overwrite(a, b);
  rt.overwrite(b, savedA);
  assert.notStrictEqual(a.name, b.name, "revswap must not leave a.name and b.name aliased");
  assert.strictEqual(a.name.vec.ptr.$b, bufB);
  assert.strictEqual(b.name.vec.ptr.$b, bufA);

  // 5. Same-variant tracked plain child still preserves identity in place
  const leaf = { x: 1, y: 2 };
  const eSame = { TAG: 0, _0: leaf };
  rt._track_field(eSame, "_0", 4, 12);
  rt.overwrite(eSame, { TAG: 0, _0: { x: 77, y: 88 } });
  assert.strictEqual(eSame._0, leaf);
  assert.strictEqual(leaf.x, 77);
  assert.strictEqual(leaf.y, 88);

  // 6. Slot record `{ $b, $o }` is never overwritten in place even if tracked
  const oldSlot = { $b: [10], $o: 0 };
  const newSlot = { $b: [20], $o: 0 };
  const holder = { p: oldSlot };
  rt._track_field(holder, "p", 0, 8);
  rt.overwrite(holder, { p: newSlot });
  assert.strictEqual(holder.p, newSlot);
  assert.strictEqual(oldSlot.$b[0], 10);
});

test("pod_unbyte_view preserves zeroed Uint8Array (i29) and supports byte copy/views with alloc-retyped POD blocks (core/369)", () => {
  const rt = makeRuntime();
  void rt._bv_enable;
  const dagPair = ["u32", "u32", ["s", 8, [0, "a", 0, 4], [4, "b", 1, 4]]];

  const a = rt.alloc_zeroed(32, 4);
  const p = rt.pod_unbyte_view(a, 8, dagPair);
  p.$b[p.$o + 0] = { a: 10, b: 11 };
  p.$b[p.$o + 1] = { a: 20, b: 21 };
  assert.ok(ArrayBuffer.isView(a.$b) && a.$b.constructor.name === "Uint8Array", "zeroed Uint8Array stays byte-backed for i29");
  const aBytes = rt.byte_slice_ref({ $b: a.$b, $o: 8, $l: 8 }, false);
  assert.strictEqual(aBytes.$b[aBytes.$o], 20);
  assert.strictEqual(aBytes.$b[aBytes.$o + 4], 21);

  const b = rt.alloc(32, 4);
  const pb = rt.pod_unbyte_view(b, 8, dagPair);
  rt.copy_nonoverlapping({ $b: b.$b, $o: 16 }, { $b: a.$b, $o: 8 }, 8);
  pb.$b[pb.$o + 2].a = 999;
  assert.strictEqual(p.$b[p.$o + 1].a, 20);
  assert.strictEqual(pb.$b[pb.$o + 2].a, 999);
  assert.strictEqual(pb.$b[pb.$o + 2].b, 21);

  // Reverse byte copy from POD-retyped `b` back into `a`
  rt.copy_nonoverlapping({ $b: a.$b, $o: 24 }, { $b: b.$b, $o: 16 }, 8);
  assert.strictEqual(p.$b[p.$o + 3].a, 999);
  assert.strictEqual(p.$b[p.$o + 3].b, 21);

  // Direct byte_slice_ref and read_byte on POD-retyped `b`
  const bSlice = rt.byte_slice_ref({ $b: b.$b, $o: 16, $l: 8 }, false);
  assert.strictEqual(bSlice.$b[bSlice.$o + 4], 21);
  assert.strictEqual(rt.read_byte({ $b: b.$b, $o: 20 }, false), 21);

  rt.dealloc(a, 32, 4);
  rt.dealloc(b, 32, 4);
});

test("tail_slice_raw keeps record unboxed when bo is omitted and tracks parent slot when bo > 0", () => {
  const rt = makeRuntime();

  const rec1 = { header: 9, data: [1, 2, 3] };
  const slot1 = { $b: [null, rec1], $o: 1 };
  const t1 = rt.tail_slice_raw({ $p: slot1, $m: 3 }, "data");
  assert.strictEqual(t1.$b, rec1.data);
  assert.strictEqual(t1.$o, 0);
  assert.strictEqual(t1.$l, 3);
  assert.strictEqual(rt._boxes.has(rec1), false);

  const rec2 = { header: 9, data: [4, 5] };
  const slot2 = rt.alloc(16, 4);
  slot2.$b[0] = rec2;
  const t2 = rt.tail_slice_raw({ $p: slot2, $m: 2 }, "data", 8);
  assert.strictEqual(t2.$b, rec2.data);
  assert.strictEqual(rt._boxes.get(rec2), slot2);
  const fslot = rt._boxes.get(rec2.data);
  assert.strictEqual(fslot.$b, rec2);
  assert.strictEqual(fslot.$o, "data");
  assert.strictEqual(fslot.$bo, 8);
  rt.dealloc(slot2, 16, 4);
});

test("offset_from unwraps _chunk_view_of and mixed window/byte views (n05)", () => {
  const rt = makeRuntime();
  void rt._bv_enable;

  for (const arr of [[10, 20, 30, 40, 50, 60, 70, 80], new Uint32Array([10, 20, 30, 40, 50, 60, 70, 80])]) {
    const ch0 = rt.chunk_slice({ $b: arr, $o: 2 }, 3, 2, 4);
    const ch1 = rt.chunk_slice({ $b: arr, $o: 4 }, 2, 2, 4);
    const arrChunks = { $b: arr, $o: 0, $w: 2 };
    assert.strictEqual(rt.offset_from(ch0, arrChunks, 8), 1);
    assert.strictEqual(rt.offset_from(ch1, ch0, 8), 1);
    assert.strictEqual(rt.offset_from(rt.scale(ch1, 8), rt.scale(ch0, 8)), 8);
    assert.strictEqual(rt.offset_from(rt.scale(ch1, 8), { $b: arr, $o: 2, $w: 2 }, 8), 1);
  }
});

test("erased scaled stride arrays (r01) and erased struct pairs (r11) preserve deref, slice_from_parts, and offset_from", () => {
  const rt = makeRuntime();
  void rt._bv_enable;

  // r01: *const [u32; 2] -> *const () -> *const u32 / *const u8 (plain Array & TypedArray)
  for (const arr of [[10, 20, 30, 40, 50, 60], new Uint32Array([10, 20, 30, 40, 50, 60])]) {
    const p0 = { $b: arr, $o: 0, $l: 6 };
    const pPair = { $b: arr, $o: 2, $w: 2 };
    const erased = rt.erase_array(pPair, 2, 4, 8);
    const back32 = rt.thin(erased, 4);
    const back8 = rt.thin(erased, 1);
    assert.strictEqual(rt.offset_from(back32, p0, 4), 2);
    assert.strictEqual(rt.offset_from(rt.scale_scalar(back32, 4, "u32"), rt.scale_scalar(p0, 4, "u32")), 8);
    assert.strictEqual(rt.offset_from(back8, rt.scale_scalar(p0, 4, "u32")), 8);
    assert.strictEqual(back32.$b[back32.$o], 30);
    const sl = rt.slice_from_parts(back32, 2);
    assert.strictEqual(sl.$b[sl.$o], 30);
    assert.strictEqual(sl.$b[sl.$o + 1], 40);
  }

  // Exact-length [u32; 2] erased via erase_array + tuple (u32, u32) erased via erase_indirect
  const exactArr = [10, 20];
  const exactErased = rt.erase_array({ $b: exactArr, $o: 0, $w: 2 }, 2, 4, 8);
  const exactBack32 = rt.thin(exactErased, 4);
  assert.strictEqual(exactBack32.$b[exactBack32.$o], 10);
  assert.strictEqual(exactBack32.$b[exactBack32.$o + 1], 20);

  const tup = [10, 20];
  const tupErased = rt.erase_indirect(rt.box(tup), 8);
  const tupBack = rt.thin(tupErased, 8);
  assert.strictEqual(tupBack.$b[tupBack.$o], tup);

  // BYTE_LAYOUT union Uint8Array(8) keeps whole-union slot at size 8 and byte slot at size 1
  const unionBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const unionSlot = rt.thin(unionBytes, 8);
  assert.strictEqual(unionSlot.$b[unionSlot.$o], unionBytes);
  const unionByte = rt.thin(unionBytes, 1);
  assert.strictEqual(unionByte.$b[unionByte.$o], 1);

  // r11: *const u32 -> *const Pair32 -> add(2) -> *const () -> *const u32
  const arr = [10, 20, 30, 40, 50, 60];
  const p0 = { $b: arr, $o: 0, $l: 6 };
  const dagPair = [0, ["s", 2, [0, "a", 0, 1], [1, "b", 0, 1]]];
  const pairBase = rt.pod_unelem_view(p0, 2, dagPair);
  const pSp = { $b: pairBase.$b, $o: pairBase.$o + 2 };
  const erasedPair = rt.note_prefix(rt.erase_indirect(pSp, 8), [8, "a", 4]);
  const back = rt.thin(erasedPair, 4);
  assert.strictEqual(rt.offset_from(back, p0, 4), 4);
  assert.strictEqual(rt.offset_from(rt.scale_scalar(back, 4, "u32"), rt.scale_scalar(p0, 4, "u32")), 16);
  assert.strictEqual(back.$b[back.$o], 50);

  // Explicit $pr prefix pointer over pod_unelem_view also computes exact offset_from/byte_offset_from
  const directPr = { $b: erasedPair, $o: "a", $pr: { $b: pairBase.$b, $o: 2, $es: 8 }, $ps: 8 };
  assert.strictEqual(rt.offset_from(directPr, p0, 4), 4);
  assert.strictEqual(rt.offset_from(rt.scale_scalar(directPr, 4, "u32"), rt.scale_scalar(p0, 4, "u32")), 16);
});

test("wrapping_byte_add/sub roundtrips on scalar fields and zero-offset prefix fields (r06)", () => {
  const rt = makeRuntime();
  void rt._bv_enable;

  const s = { a: 10, tag: "hi" };
  const pField = { $b: s, $o: "a", $bo: 0 };
  // wrapping_byte_add(16)
  const add16Bytes = rt.offset(rt.scale_scalar(pField, 4, "u32"), 16, 1);
  const oob = rt.thin(add16Bytes, 4);
  assert.throws(() => oob.$b[oob.$o], /leaves its scalar field/);
  // wrapping_byte_sub(16)
  const backBytes = rt.offset(rt.scale_scalar(oob, 4, "u32"), -16, 1);
  const q = rt.thin(backBytes, 4);
  assert.strictEqual(q.$b, s);
  assert.strictEqual(q.$o, "a");
  q.$b[q.$o] += 5;
  assert.strictEqual(s.a, 15);

  // wrapping_byte_sub(16).wrapping_byte_add(16) roundtrip via $fp
  const sub16 = rt.thin(rt.offset(rt.scale_scalar(pField, 4, "u32"), -16, 1), 4);
  const backFromSub = rt.thin(rt.offset(rt.scale_scalar(sub16, 4, "u32"), 16, 1), 4);
  assert.strictEqual(backFromSub.$b, s);
  assert.strictEqual(backFromSub.$o, "a");

  // Zero-offset prefix field roundtrip
  const pPref = { $b: s, $o: "a", $pr: rt.box(s), $ps: 16 };
  const prefOob = rt.thin(rt.offset(rt.scale_scalar(pPref, 4, "u32"), 16, 1), 4);
  assert.throws(() => prefOob.$b[prefOob.$o], /outside its zero-offset/);
  const prefBack = rt.thin(rt.offset(rt.scale_scalar(prefOob, 4, "u32"), -16, 1), 4);
  assert.strictEqual(prefBack, pPref);
});

test("write_bytes handles non-zero byte patterns on [bool; N], byte TypedArrays, MaybeUninit<[u8; N]>, and fails closed on [u32; N] (r08)", () => {
  const rt = makeRuntime();

  // [bool; 4] boxed local updates in place
  const bArr = [false, false, false, false];
  rt.write_bytes(rt.box(bArr), 1, 1, [false, false, false, false]);
  assert.deepStrictEqual(bArr, [true, true, true, true]);
  rt.write_bytes(rt.box(bArr), 0, 1, [false, false, false, false]);
  assert.deepStrictEqual(bArr, [false, false, false, false]);

  // Nested [[bool; 2]; 2]
  const nestedBool = [[false, false], [false, false]];
  rt.write_bytes(rt.box(nestedBool), 1, 1, [[false, false], [false, false]]);
  assert.deepStrictEqual(nestedBool, [[true, true], [true, true]]);

  // [u8; 4] & [i8; 4] TypedArray templates update in place
  const u8Ta = new Uint8Array(4);
  rt.write_bytes(rt.box(u8Ta), 0x5A, 1, new Uint8Array(4));
  assert.deepStrictEqual(Array.from(u8Ta), [0x5A, 0x5A, 0x5A, 0x5A]);

  const i8Ta = new Int8Array(4);
  rt.write_bytes(rt.box(i8Ta), 0xFE, 1, new Int8Array(4));
  assert.deepStrictEqual(Array.from(i8Ta), [-2, -2, -2, -2]);

  // MaybeUninit<[u8; 6]> slot holding a Uint8Array with Array zero template
  const muSlot = { $b: [new Uint8Array(6)], $o: 0 };
  rt.write_bytes(muSlot, 0x7E, 1, [0, 0, 0, 0, 0, 0]);
  assert.ok(muSlot.$b[0] instanceof Uint8Array);
  assert.deepStrictEqual(Array.from(muSlot.$b[0]), [0x7E, 0x7E, 0x7E, 0x7E, 0x7E, 0x7E]);

  // Byte-pattern callback on plain [u8; 4] updates in place; untyped [0, 0, 0, 0] fails closed
  // because [u8; 4] vs [i8; 4] signedness cannot be distinguished without a typed template/fn.
  const u8Plain = [0, 0, 0, 0];
  rt.write_bytes(rt.box(u8Plain), 0x5A, 1, (b) => [b, b, b, b], 4);
  assert.deepStrictEqual(u8Plain, [0x5A, 0x5A, 0x5A, 0x5A]);
  assert.throws(() => rt.write_bytes(rt.box(u8Plain), 0x5A, 1, [0, 0, 0, 0], 4), /wider than a byte/);

  // [u32; 3] without byte-sized proof MUST fail closed (never silently fill 0x55 into u32 lanes)
  const u32Arr = [0, 0, 0];
  assert.throws(() => rt.write_bytes(rt.box(u32Arr), 0x55, 1, [0, 0, 0]), /wider than a byte/);
  assert.throws(() => rt.write_bytes(rt.box(u32Arr), 0x55, 1, [0, 0, 0], 12), /wider than a byte/);
});

test("C3: slice_from_parts preserves $es/$pr/byte-views and resolves nested $fp chains", () => {
  const rt = makeRuntime();
  void rt._bv_enable;

  // 1. parentSlot with $es preserves $es on element slice and fails closed on byte=1 non-scalar slice.
  const inner1 = { x: 42 };
  const outer1 = { pad: 0, inner: inner1 };
  const arr = [{ pad: 0, inner: { x: 1 } }, outer1];
  rt._boxes.set(outer1, { $b: arr, $o: 1, $es: 16 });
  rt._boxes.set(inner1, { $b: outer1, $o: "inner", $f: 1, $bo: 8 });
  const fpEs = { $b: undefined, $fp: outer1, $fk: "inner", $bo: -8 };

  const slEs = rt.slice_from_parts(fpEs, 1);
  assert.strictEqual(slEs.$b, arr);
  assert.strictEqual(slEs.$o, 1);
  assert.strictEqual(slEs.$l, 1);
  assert.strictEqual(slEs.$es, 16);
  assert.strictEqual(slEs.$b[slEs.$o], outer1);
  assert.throws(() => rt.slice_from_parts(fpEs, 16, 1), /cannot view 16-byte non-scalar/);

  // 2. parentSlot with $pr/$ps preserves prefix metadata instead of dropping it.
  const innerPr = { v: 7 };
  const outerPr = { inner: innerPr };
  const prArr = [outerPr];
  const rootSlot = { $b: [prArr], $o: 0 };
  rt._boxes.set(outerPr, { $b: prArr, $o: 0, $pr: rootSlot, $ps: 24 });
  rt._boxes.set(innerPr, { $b: outerPr, $o: "inner", $f: 1, $bo: 8 });
  const fpPr = { $b: undefined, $fp: outerPr, $fk: "inner", $bo: -8 };

  const slPr = rt.slice_from_parts(fpPr, 1);
  assert.strictEqual(slPr.$b, prArr);
  assert.strictEqual(slPr.$o, 0);
  assert.strictEqual(slPr.$l, 1);
  assert.strictEqual(slPr.$pr, rootSlot);
  assert.strictEqual(slPr.$ps, 24);

  // 3. parentSlot backed by a tagged _byte_view runs _bv.slice when byte=-1 (sign conversion & bounds).
  const u32Raw = new Uint32Array([0x01020304, 0xfefdfcfb]);
  const u32Bv = rt._byte_view(u32Raw, 4, "u32", false);
  const innerBv = { k: 9 };
  const parentBv = Object.freeze({ inner: innerBv });
  rt._boxes.set(parentBv, { $b: u32Bv, $o: 4 });
  rt._boxes.set(innerBv, { $b: parentBv, $o: "inner", $f: 1, $bo: 8 });
  const fpBv = { $b: undefined, $fp: parentBv, $fk: "inner", $bo: -8 };

  const signedSl = rt.slice_from_parts(fpBv, 4, -1);
  assert.strictEqual(signedSl.$o, 4);
  assert.strictEqual(signedSl.$l, 4);
  assert.strictEqual(signedSl.$b[signedSl.$o], -5); // 0xfb as i8
  assert.throws(() => rt.slice_from_parts(fpBv, 16, -1), /exceeds 8-byte scalar storage/);

  // 4. 2-level nested field-back chain (outer -> mid -> inner) both via normal $f=1 and nested $fp.
  const nestedInner = { v: 123 };
  const nestedMid = { pad: 0, inner: nestedInner };
  const nestedOuter = { hdr: 0, mid: nestedMid };
  const nestedArr = [nestedOuter];
  rt._boxes.set(nestedOuter, { $b: nestedArr, $o: 0, $es: 32 });
  rt._boxes.set(nestedMid, { $b: nestedOuter, $o: "mid", $f: 1, $bo: 8 });
  rt._boxes.set(nestedInner, { $b: nestedMid, $o: "inner", $f: 1, $bo: 8 });

  const slMid = rt.slice_from_parts({ $b: undefined, $fp: nestedMid, $fk: "inner", $bo: -8 }, 1);
  assert.strictEqual(slMid.$l, 1);
  assert.strictEqual(slMid.$b[slMid.$o], nestedMid);
  const pBackOuter = rt._extract_field_back({ $b: slMid.$b, $o: -8 });
  const slOuter = rt.slice_from_parts(pBackOuter, 1);
  assert.strictEqual(slOuter.$b, nestedArr);
  assert.strictEqual(slOuter.$o, 0);
  assert.strictEqual(slOuter.$es, 32);

  // Direct 2-level $fp chain where parentSlot itself has $fp !== undefined.
  const sibA = { tag: 1 };
  const deepOuter = { a: sibA };
  const deepArr = [deepOuter];
  const deepInner = { tag: 2 };
  const deepMid = Object.freeze({ inner: deepInner });
  rt._boxes.set(deepOuter, { $b: deepArr, $o: 0, $es: 40 });
  rt._boxes.set(sibA, { $b: deepOuter, $o: "a", $f: 1, $bo: 16 });
  rt._boxes.set(deepInner, { $b: deepMid, $o: "inner", $f: 1, $bo: 8 });
  rt._boxes.set(deepMid, { $b: undefined, $fp: deepOuter, $fk: "a", $bo: -16 });

  const slDeep = rt.slice_from_parts({ $b: undefined, $fp: deepMid, $fk: "inner", $bo: -8 }, 1);
  assert.strictEqual(slDeep.$b, deepArr);
  assert.strictEqual(slDeep.$o, 0);
  assert.strictEqual(slDeep.$l, 1);
  assert.strictEqual(slDeep.$es, 40);
  assert.strictEqual(slDeep.$fp, undefined);

  // Cycle guard: cyclic $fp entries terminate without overflowing the stack.
  const cycF1 = { k: 1 };
  const cycF2 = { k: 2 };
  const cycA = Object.freeze({ f: cycF1 });
  const cycB = Object.freeze({ f: cycF2 });
  rt._boxes.set(cycF1, { $b: cycA, $o: "f", $f: 1, $bo: 8 });
  rt._boxes.set(cycF2, { $b: cycB, $o: "f", $f: 1, $bo: 8 });
  rt._boxes.set(cycA, { $b: undefined, $fp: cycB, $fk: "f", $bo: -8 });
  rt._boxes.set(cycB, { $b: undefined, $fp: cycA, $fk: "f", $bo: -8 });
  const slCyc = rt.slice_from_parts({ $b: undefined, $fp: cycA, $fk: "f", $bo: -8 }, 1);
  assert.strictEqual(slCyc.$l, 1);
});

test("H3: World-2 recoverAddr handles TypedArray views, subarrays, DataView, scaled numeric $b, and chunk views", () => {
  const rt = makeRuntime();
  void rt._bv_enable;

  const W2_BASE = 0x80000000;
  const blkA = rt.w2_alloc(256, 16);
  const blkB = rt.w2_alloc(256, 16);
  const offA = blkA & 0x7fffffff;
  const offB = blkB & 0x7fffffff;
  const w2 = rt._w2;

  // 1. Subarrays of u8 / i8 with element scale ($es) and byte scale ($s).
  const u8Sub = w2.u8.subarray(16);
  assert.strictEqual(w2.recover_addr({ $b: u8Sub, $o: 2 }), (W2_BASE + 18) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: u8Sub, $o: 2, $es: 4 }), (W2_BASE + 24) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: u8Sub, $o: 3, $s: 4 }), (W2_BASE + 19) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.i8.subarray(20), $o: 5 }), (W2_BASE + 25) >>> 0);

  // 2. Wider TypedArray views & subarrays (u16, i16, u32, i32, f32, f64) and DataView over W2 ab.
  assert.strictEqual(w2.recover_addr({ $b: w2.u16, $o: 5 }), (W2_BASE + 10) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.i16.subarray(4), $o: 3 }), (W2_BASE + 14) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.u32, $o: 2 }), (W2_BASE + 8) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.u32.subarray(4), $o: 2 }), (W2_BASE + 24) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.u32.subarray(4), $o: 3, $s: 4 }), (W2_BASE + 19) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.i32.subarray(8), $o: 1 }), (W2_BASE + 36) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.f32.subarray(8), $o: 1 }), (W2_BASE + 36) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.f64, $o: 3 }), (W2_BASE + 24) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: w2.f64.subarray(2), $o: 1 }), (W2_BASE + 24) >>> 0);
  assert.strictEqual(
    w2.recover_addr({ $b: new DataView(w2.u8.buffer, 32, 64), $o: 5 }),
    (W2_BASE + 37) >>> 0,
  );

  // 3. Scaled numeric $b ($es and $s) and rejection of World-1 / wrapped non-W2 bases.
  assert.strictEqual(w2.recover_addr({ $b: blkA, $o: 3, $es: 4 }), (blkA + 12) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: blkA, $o: 3, $s: 4 }), (blkA + 3) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: blkA, $o: 3, $s: 4, $es: 4 }), (blkA + 3) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: new Uint32Array(8), $o: 2 }), 0);
  assert.strictEqual(w2.recover_addr({ $b: new Uint8Array(16).subarray(4), $o: 2 }), 0);
  assert.strictEqual(w2.recover_addr({ $b: 0, $o: -1 }), 0);
  assert.strictEqual(w2.recover_addr({ $b: 4096, $o: -8192 }), 0);

  // 4. _chunk_view_of, _element_view_of, and _scalar_view_of over World-2 views & subarrays.
  const chU32 = rt.chunk_slice({ $b: w2.u32, $o: (offA >>> 2) + 3 }, 4, 2, 4);
  assert.strictEqual(w2.recover_addr({ $b: chU32.$b, $o: 1 }), (blkA + 20) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: chU32.$b, $o: 3, $s: 8 }), (blkA + 15) >>> 0);

  const u32A = w2.u32.subarray(offA >>> 2, (offA >>> 2) + 16);
  const chU32Sub = rt.chunk_slice({ $b: u32A, $o: 2 }, 4, 2, 4);
  assert.strictEqual(w2.recover_addr({ $b: chU32Sub.$b, $o: 1 }), (blkA + 16) >>> 0);
  assert.strictEqual(w2.recover_addr({ $b: chU32Sub.$b, $o: 1, $s: 8 }), (blkA + 9) >>> 0);
  assert.strictEqual(w2.recover_addr(rt.box(chU32Sub.$b[1])), (blkA + 16) >>> 0);

  const chU8Sub = rt.chunk_slice({ $b: w2.u8.subarray(offA), $o: 4 }, 4, 4, 1);
  assert.strictEqual(w2.recover_addr({ $b: chU8Sub.$b, $o: 2 }), (blkA + 12) >>> 0);

  const unalignedScalar = rt._scalar_view({ $b: w2.u8.subarray(offA), $o: 5 }, 4, "u32");
  assert.strictEqual(w2.recover_addr(unalignedScalar), (blkA + 5) >>> 0);

  // 5. End-to-end overlapping copy, chunk copy_nonoverlapping, offset_from, and dealloc via W2 subarrays.
  for (let i = 0; i < 8; i++) u32A[i] = 100 + i;
  // Overlapping shift right by 2 u32s: dst is bare W2 addr, src is u32 subarray slot!
  rt.copy((blkA + 8) >>> 0, { $b: u32A, $o: 0 }, 6, undefined, true, 4);
  assert.deepStrictEqual(
    Array.from(u32A.subarray(0, 8)),
    [100, 101, 100, 101, 102, 103, 104, 105],
  );
  // Copy 3 chunks (24 bytes) from chunk_view over u32 subarray to blkB.
  rt.copy_nonoverlapping(blkB, { $b: chU32Sub.$b, $o: 0 }, 3, undefined, true, 8);
  assert.deepStrictEqual(
    Array.from(w2.u32.subarray(offB >>> 2, (offB >>> 2) + 6)),
    [100, 101, 102, 103, 104, 105],
  );
  assert.strictEqual(rt.offset_from({ $b: u32A, $o: 3 }, blkA, 4), 3);

  // Dealloc via TypedArray subarray views over World-2 ab.
  rt.dealloc({ $b: w2.u32.subarray(offB >>> 2), $o: 0 }, 256, 16);
  rt.dealloc({ $b: u32A, $o: 0 }, 256, 16);
});

