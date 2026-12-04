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

test("nv_to_arr, nv_ssr_join, and ssr_esc handle empty, over-capacity, and HTML escaping", () => {
  const rt = makeRuntime();
  const empty = rt.nv_to_arr({ buf: Object.freeze([]), len: 0 });
  assert.equal(empty.length, 0);
  const exact = [1, 2, 3];
  assert.equal(rt.nv_to_arr({ buf: exact, len: 3 }), exact);
  const over = [1, 2, undefined, undefined];
  const shrunk = rt.nv_to_arr({ buf: over, len: 2 });
  assert.equal(shrunk, over);
  assert.deepEqual(Array.from(shrunk), [1, 2]);

  assert.equal(rt.nv_ssr_join({ buf: Object.freeze([]), len: 0 }), "");
  assert.equal(rt.nv_ssr_join({ buf: ["<a>", "<b>", undefined], len: 2 }), "<a><b>");

  assert.equal(rt.ssr_esc("plain text 123"), "plain text 123");
  assert.equal(rt.ssr_esc(`Hi & <"x">'`), "Hi &amp; &lt;&quot;x&quot;&gt;&#x27;");
  assert.equal(rt.ssr_esc(42), "42");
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
