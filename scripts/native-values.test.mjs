import assert from "node:assert/strict";
import test from "node:test";
import { types } from "node:util";
import { readFileSync } from "node:fs";
import vm from "node:vm";

import "../runtime/shim.js";
import { minimalShim } from "./test-runtime-shim.mjs";

const rt = globalThis.__rt;

test("empty slices preserve the identity and address of their dangling pointer", () => {
  const first = rt.slice_from_parts(1, 0);
  const second = rt.slice_from_parts(1, 0);
  assert.equal(first.$l, 0);
  assert.equal(rt.ptr_eq(first, second), true);
  assert.equal(rt.addr(first, 1), 1);
});

test("heap byte slices retain bytes, partial tails, and aliases after growth", () => {
  let pointer = rt.alloc(33, 1);
  pointer.$b.fill(0x61);
  const bytes = rt.byte_slice_ref(rt.slice_from_parts(pointer, 33));
  const words = rt.unscale_scalar(bytes, 4, () => 0, "u32");
  assert.equal(words.$b[0], 0x61616161);
  assert.equal(bytes.$b.length, 33);
  assert.equal(bytes.$b[32], 0x61);
  words.$b[1] = 0x12345678;
  assert.deepEqual(bytes.$b.slice(4, 8), [0x78, 0x56, 0x34, 0x12]);
  assert.equal(rt.addr(words, 4), rt.addr(bytes, 1));
  assert.equal(rt.addr({ $b: words.$b, $o: 1 }, 4), rt.addr({ $b: bytes.$b, $o: 4 }, 1));
  assert.throws(() => rt.unscale(bytes, 4, () => ({})), /already holds 1-byte elements/);

  pointer = rt.realloc(pointer, 33, 1, 58);
  pointer.$b.fill(0x62, 33);
  const grown = rt.unscale_scalar(rt.byte_slice_ref(rt.slice_from_parts(pointer, 58)), 4, () => 0, "u32");
  assert.equal(grown.$b, words.$b);
  assert.equal(grown.$b[13], 0x62626262);
  assert.equal(pointer.$b[57], 0x62);
  rt.dealloc(pointer, 58, 1);
  assert.throws(() => rt.unscale_scalar(pointer, 4, () => 0, "u32"), /freed/);

  const fresh = rt.alloc_zeroed(12, 4);
  rt.slice_from_parts(fresh, 12);
  const integers = rt.unscale_scalar(fresh, 4, () => 0, "u32");
  assert.equal(integers.$b.length, 3);
  assert.deepEqual([...integers.$b], [0, 0, 0]);
  rt.dealloc(integers, 12, 4);
});

test("zero-offset aggregate projection is reversible but standalone values are not", () => {
  const leaf = { len: 0 };
  const internal = { data: leaf, edges: [] };
  const allocation = [internal];
  const projected = rt.prefix({ $b: allocation, $o: 0 }, "data", 24);
  const restored = rt.unproject(projected, "data");

  assert.equal(restored.$b[restored.$o], internal);
  assert.throws(
    () => rt.unproject({ $b: [leaf], $o: 0 }, "data"),
    /does not name the required zero-offset aggregate field/,
  );
});

test("scalar byte views alias storage and aggregate byte punning still refuses", () => {
  const bytes = [0x78, 0x56, 0x34, 0x12, 0xff, 0xff, 0xff, 0xff];
  const pointer = { $b: bytes, $o: 0 };
  const words = rt.unscale_scalar(pointer, 4, () => 0, "u32");

  assert.equal(words.$b[words.$o], 0x12345678);
  assert.equal(words.$b[words.$o + 1], 0xffffffff);
  words.$b[words.$o] = 0x89abcdef;
  assert.deepEqual(bytes.slice(0, 4), [0xef, 0xcd, 0xab, 0x89]);
  assert.deepEqual(rt.scale(words, 4), pointer);
  assert.equal(rt.addr(words, 4), rt.addr(pointer, 1));
  assert.equal(rt.unscale_scalar(pointer, 4, () => 0, "u32").$b, words.$b);

  const signed = rt.unscale_scalar(pointer, 4, () => 0, "i32");
  assert.equal(signed.$b[signed.$o], -1985229329);
  const badUnscaled = rt.unscale(pointer, 4, () => ({ value: 0 }), null);
  assert.throws(
    () => badUnscaled.$b[badUnscaled.$o],
    /is not a byte view of 4-byte elements/,
  );
  assert.throws(
    () => {
      badUnscaled.$b[badUnscaled.$o] = { value: 1 };
    },
    /is not a byte view of 4-byte elements/,
  );
  assert.throws(
    () => rt.slice_from_parts(badUnscaled, 1),
    /is not a byte view of 4-byte elements/,
  );
  assert.equal(rt.slice_from_parts(badUnscaled, 0).$l, 0);
  assert.equal(rt.ptr_eq(badUnscaled, pointer), true);
  assert.deepEqual(rt.scale(badUnscaled, 4), pointer);
  // An unaligned word is the bytes at its offset (MIRES-018), in the view of its own phase.
  const odd = rt.unscale_scalar({ $b: bytes, $o: 1 }, 4, () => 0, "u32");
  assert.equal(odd.$b[odd.$o], 0xff89abcd);
  assert.notEqual(odd.$b, words.$b);
  assert.equal(rt.unscale_scalar({ $b: bytes, $o: 1 }, 4, () => 0, "u32").$b, odd.$b);
  assert.deepEqual(rt.scale(odd, 4), { $b: bytes, $o: 1 });
  assert.equal(rt.addr(odd, 4), rt.addr(pointer, 1) + 1);
  odd.$b[odd.$o] = 0x01020304;
  assert.deepEqual(bytes.slice(0, 6), [0xef, 0x04, 0x03, 0x02, 0x01, 0xff]);
  assert.equal(words.$b[words.$o], 0x020304ef);
  const half = rt.unscale_scalar({ $b: bytes, $o: 3 }, 2, () => 0, "u16");
  assert.equal(half.$b[half.$o], 0x0102);
  assert.equal(half.$b[half.$o + 1], 0xffff);
  assert.throws(
    () => rt.unscale_scalar({ $b: bytes, $o: 1 }, 2, () => 0, "u32"),
    /cannot form a u32 scalar view/,
  );
});

test("native f64 strings match Rust default Display", () => {
  const cases = [
    [NaN, "NaN"],
    [Infinity, "inf"],
    [-Infinity, "-inf"],
    [0, "0"],
    [-0, "-0"],
    [1 / 3, "0.3333333333333333"],
    [7.5e-11, "0.000000000075"],
    [1.9971e20, "199710000000000000000"],
    [1e23, "100000000000000000000000"],
    [2 ** 64, "18446744073709552000"],
    [1.00000762939453125, "1.0000076293945313"],
    [Number.MIN_VALUE, "0." + "0".repeat(323) + "5"],
    [Number.MAX_VALUE, "17976931348623157" + "0".repeat(292)],
  ];

  for (const [value, expected] of cases) {
    const actual = rt.native_f64_to_string(value);
    assert.deepEqual(actual, { text: expected, cap: expected.length, len: expected.length });
  }
});

test("host dec2flt (parse_f64 and parse_f32) matches Rust grammar and double-rounding rules", () => {
  for (const bad of ["", " ", "+", "-", ".", "1e", "1e+", "0x10", "1_0", " 1.0", "1.0 ", "infin", "nana"]) {
    assert.equal(rt.parse_f64(bad), undefined);
    assert.equal(rt.parse_f32(bad), undefined);
  }
  assert.equal(Object.is(rt.parse_f64("-0.0"), -0), true);
  assert.equal(Object.is(rt.parse_f32("-0.0"), -0), true);
  assert.equal(rt.parse_f64("+Infinity"), Infinity);
  assert.equal(rt.parse_f64("-inf"), -Infinity);
  assert.equal(Number.isNaN(rt.parse_f64("NaN")), true);
  assert.equal(Number.isNaN(rt.parse_f64("-nan")), true);
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, rt.parse_f64("-nan"), false);
  assert.equal(dv.getUint32(0, false) >>> 31, 1);

  // Known f32 double-rounding traps
  const f32Bits = (v) => {
    dv.setFloat32(0, v, false);
    return dv.getUint32(0, false);
  };
  assert.equal(f32Bits(rt.parse_f32("7.038531e-26")), 0x15ae43fd);
  assert.equal(f32Bits(rt.parse_f32("1.000000059604644775390625")), 0x3f800000);
  assert.equal(f32Bits(rt.parse_f32("1.00000005960464477539062500000000000000000000001")), 0x3f800001);
  assert.equal(f32Bits(rt.parse_f32("1.000000178813934326171875")), 0x3f800002);
  assert.equal(f32Bits(rt.parse_f32("1.00000017881393432617187499999999999999999999999")), 0x3f800001);
  assert.equal(f32Bits(rt.parse_f32("3.40282356779733661637539395458142568447999999e38")), 0x7f7fffff);
  assert.equal(f32Bits(rt.parse_f32("3.40282356779733661637539395458142568448000001e38")), 0x7f800000);
  assert.equal(f32Bits(rt.parse_f32("7.006492321624085354618647916449580656401309709382578858785341419448955413429303007433190941810607910156249e-46")), 0x00000000);
  assert.equal(f32Bits(rt.parse_f32("7.006492321624085354618647916449580656401309709382578858785341419448955413429303007433190941810607910156251e-46")), 0x00000001);
});

test("host float fixed/f32-shortest and integer hex/dec formatters match Rust", () => {
  assert.equal(rt.fmt_float_fixed(0.5, 0, false), "0");
  assert.equal(rt.fmt_float_fixed(1.5, 0, false), "2");
  assert.equal(rt.fmt_float_fixed(2.5, 0, false), "2");
  assert.equal(rt.fmt_float_fixed(3.5, 0, false), "4");
  assert.equal(rt.fmt_float_fixed(-0.0, 3, false), "-0.000");
  assert.equal(rt.fmt_float_fixed(NaN, 2, true), "NaN");
  assert.equal(rt.fmt_float_fixed(Infinity, 2, true), "+inf");
  assert.equal(rt.fmt_float_fixed(1.005, 2, false), "1.00");
  assert.equal(rt.fmt_float_fixed(1e25, 0, false), "10000000000000000905969664");
  assert.equal(rt.native_f32_to_string(Math.fround(0.1)).text, "0.1");
  assert.equal(rt.native_f32_to_string(Math.fround(1 / 3)).text, "0.33333334");
  assert.equal(rt.fmt_int_hex(-1, 8, false, 0, false, false), "ff");
  assert.equal(rt.fmt_int_hex(-1, 32, false, 0, false, false), "ffffffff");
  assert.equal(rt.fmt_int_hex(10, 8, true, 6, false, true), "   0xA");
  assert.equal(rt.fmt_int_hex(10, 8, false, 6, true, true), "0x000a");
  assert.equal(rt.fmt_int_hex(BigInt("-1"), 64, false, 0, false, false), "ffffffffffffffff");
  assert.equal(rt.fmt_int_dec(-42, 5, true, false), "-0042");
  assert.equal(rt.fmt_int_dec(42, 5, true, true), "+0042");
  assert.equal(rt.fmt_int_dec(0, 0, false, true), "+0");
});

test("wider scalar byte views alias little-endian bytes and non-scalar storage refuses", () => {
  const words = [0x0102, 0x0304];
  const ptr = { $b: words, $o: 0 };
  const bytes = rt.scale_scalar(ptr, 2, "u16");
  assert.deepEqual(Array.prototype.slice.call(bytes.$b, 0, 4), [0x02, 0x01, 0x04, 0x03]);
  assert.equal(rt.scale_scalar(ptr, 2, "u16").$b, bytes.$b);
  assert.equal(rt.addr(bytes, 1), rt.addr(ptr, 2));
  assert.equal(rt.addr({ $b: bytes.$b, $o: 2 }, 1), rt.addr({ $b: words, $o: 1 }, 2));
  assert.equal(rt.ptr_eq(bytes, ptr), true);
  assert.equal(rt.ptr_eq({ $b: bytes.$b, $o: 2 }, { $b: words, $o: 1 }), true);
  assert.equal(rt.ptr_eq({ $b: bytes.$b, $o: 1 }, { $b: words, $o: 1 }), false);

  // Live two-way mutation (u16 and signed i16).
  bytes.$b[1] = 0xfe;
  assert.equal(words[0], 0xfe02);
  words[1] = 0xabcd;
  assert.deepEqual([bytes.$b[2], bytes.$b[3]], [0xcd, 0xab]);

  const signed16 = [0];
  const sb = rt.scale_scalar({ $b: signed16, $o: 0 }, 2, "i16");
  sb.$b[0] = 0xff;
  sb.$b[1] = 0xff;
  assert.equal(signed16[0], -1);

  // Signed i8 byte view over u16 storage.
  const i8bytes = rt.scale_scalar({ $b: [0xfe02], $o: 0 }, 2, "u16", true);
  assert.deepEqual([i8bytes.$b[0], i8bytes.$b[1]], [2, -2]);

  // Round-trip back to original buffer via unscale_scalar and thin.
  const back = rt.unscale_scalar({ $b: bytes.$b, $o: 2 }, 2, () => 0, "u16");
  assert.equal(back.$b, words);
  assert.equal(back.$o, 1);
  const thinBack = rt.thin({ $b: bytes.$b, $o: 2 }, 2);
  assert.equal(thinBack.$b, words);
  assert.equal(thinBack.$o, 1);
  const thinMisaligned = rt.thin({ $b: bytes.$b, $o: 1 }, 2);
  assert.equal(rt.addr(thinMisaligned, 2), (rt.addr({ $b: words, $o: 0 }, 2) + 1) >>> 0);
  assert.throws(() => thinMisaligned.$b[thinMisaligned.$o], /not a multiple of 2/);

  // BigInt (i64) and float (f64) read/write.
  const big = [0n];
  const bb = rt.scale_scalar({ $b: big, $o: 0 }, 8, "i64");
  bb.$b[7] = 0x80;
  assert.equal(big[0], -9223372036854775808n);
  assert.equal(bb.$b[7], 0x80);

  const flt = [1.5];
  const fb = rt.scale_scalar({ $b: flt, $o: 0 }, 8, "f64");
  fb.$b[7] |= 0x80;
  assert.equal(flt[0], -1.5);

  // Heap block retyped via unscale_scalar records kind for GVN-folded raw pointers without eager Proxy.
  const allocPtr = rt.alloc(4, 2);
  assert.equal(types.isProxy(allocPtr.$b), false);
  const typed = rt.unscale_scalar(allocPtr, 2, () => 0, "u16");
  assert.equal(types.isProxy(allocPtr.$b), false);
  assert.equal(types.isProxy(typed.$b), false);
  assert.notEqual(allocPtr.$b, typed.$b);
  assert.equal(allocPtr.$b.length, 0);
  typed.$b[0] = 0x0102;
  typed.$b[1] = 0x0304;
  // Direct GVN-folded byte reads/writes, offset slice, copy, write_bytes, realloc.
  assert.deepEqual(
    [0, 1, 2, 3].map((k) => rt.read_byte({ $b: allocPtr.$b, $o: k })),
    [0x02, 0x01, 0x04, 0x03],
  );
  const gvnSlice = rt.byte_slice_ref(rt.slice_from_parts(allocPtr, 4, 1));
  assert.deepEqual(Array.prototype.slice.call(gvnSlice.$b, 0, 4), [0x02, 0x01, 0x04, 0x03]);
  const gvnOffSlice = rt.byte_slice_ref(rt.slice_from_parts({ $b: allocPtr.$b, $o: 1 }, 2, 1));
  assert.deepEqual([gvnOffSlice.$b[gvnOffSlice.$o], gvnOffSlice.$b[gvnOffSlice.$o + 1]], [0x01, 0x04]);
  assert.equal(rt.ptr_eq({ $b: allocPtr.$b, $o: 2 }, { $b: typed.$b, $o: 1 }), true);
  assert.equal(rt.ptr_eq({ $b: allocPtr.$b, $o: 1 }, { $b: typed.$b, $o: 1 }), false);
  const grown = rt.realloc(allocPtr, 4, 2, 8);
  assert.equal(grown.$b, allocPtr.$b);
  assert.equal(types.isProxy(grown.$b), false);
  typed.$b[2] = 0x0506;
  assert.deepEqual(
    [rt.read_byte({ $b: grown.$b, $o: 4 }), rt.read_byte({ $b: grown.$b, $o: 5 })],
    [0x06, 0x05],
  );
  rt.write_bytes(grown, 0x5a, 4);
  assert.deepEqual([typed.$b[0], typed.$b[1]], [0x5a5a, 0x5a5a]);
  rt.dealloc(rt.scale_scalar(typed, 2, "u16"), 8, 2);

  // Erased pointer round-trip through thin(p, 1, signed?).
  const erWords = [0xfe02, 0x7f01];
  const erased = rt.erase({ $b: erWords, $o: 0 }, 2, "u16");
  const thinU8 = rt.thin(erased, 1);
  const thinI8 = rt.thin(erased, 1, true);
  assert.deepEqual([thinU8.$b[0], thinU8.$b[1]], [2, 254]);
  assert.deepEqual([thinI8.$b[0], thinI8.$b[1]], [2, -2]);

  // Layered _scalar_view over _byte_view preserves addr() and ptr_eq().
  const layeredWords = [0x0102, 0x0304, 0x0506, 0x0708];
  const lp = { $b: layeredWords, $o: 0 };
  const lbp = rt.scale_scalar(lp, 2, "u16");
  const unal = rt.unscale_scalar({ $b: lbp.$b, $o: 1 }, 2, () => 0, "u16");
  assert.equal(unal.$b[unal.$o], 0x0401);
  assert.equal(rt.addr(unal, 2), rt.addr(lp, 2) + 1);
  assert.equal(rt.ptr_eq(unal, { $b: lbp.$b, $o: 1 }), true);
  const cross32 = rt.unscale_scalar(lbp, 4, () => 0, "u32");
  assert.equal(rt.addr(cross32, 4), rt.addr(lp, 2));
  assert.equal(rt.ptr_eq(cross32, lp), true);
  const signedView = rt.unscale_scalar(lbp, 2, () => 0, "i16");
  assert.equal(rt.addr(signedView, 2), rt.addr(lp, 2));

  // Out-of-bounds byte slice / index on scalar storage fails closed (e.g. nested [[u16; 2]; 2]).
  const inner = [0x0102, 0x0304];
  const innerBv = rt.scale_scalar({ $b: inner, $o: 0 }, 2, "u16");
  assert.throws(
    () => rt.slice_from_parts(innerBv, 8, 1),
    (err) => rt.is_abort(err) && /exceeds 4-byte/.test(err.message),
  );
  assert.throws(
    () => innerBv.$b[4],
    (err) => rt.is_abort(err) && /out of bounds/.test(err.message),
  );
  assert.throws(
    () => {
      innerBv.$b[4] = 1;
    },
    (err) => rt.is_abort(err) && /out of bounds/.test(err.message),
  );

  // Prefix scalar cast preserves aliasing byte view, addr, ptr_eq, and unproject round-trip.
  const wrap = { a: 0x11223344, b: 0x55667788 };
  const pw = rt.box(wrap);
  const pa = rt.prefix(pw, "a", 8);
  const pb = rt.scale_scalar(pa, 4, "u32");
  assert.deepEqual([pb.$b[0], pb.$b[1], pb.$b[2], pb.$b[3]], [0x44, 0x33, 0x22, 0x11]);
  assert.equal(rt.addr(pb, 1), rt.addr(pw, 8));
  assert.equal(rt.addr({ $b: pb.$b, $o: 3 }, 1), rt.addr(pw, 8) + 3);
  assert.equal(rt.ptr_eq(pb, pw), true);
  assert.throws(
    () => pb.$b[4],
    (err) => rt.is_abort(err) && /out of bounds/.test(err.message),
  );
  assert.equal(rt.unproject(rt.unscale_scalar(pb, 4, () => 0, "u32"), "a"), pw);

  // Non-scalar aggregate storage fails closed loudly on both slice and single-byte deref without Proxy.
  const pairs = [{ a: 1, b: 2 }];
  const scaledPair = rt.scale({ $b: pairs, $o: 0 }, 8);
  assert.equal(types.isProxy(scaledPair.$b), false);
  assert.throws(
    () => rt.read_byte(scaledPair),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.throws(
    () => rt.write_byte(scaledPair, 1),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.equal(rt.unscale(scaledPair, 8).$b, pairs);
  assert.throws(
    () => rt.slice_from_parts(scaledPair, 8, 1),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  const pairHeap = rt.alloc(8, 4);
  const pairTyped = rt.unscale(pairHeap, 8, () => ({ a: 0, b: 0 }));
  const rawPairSlice = rt.slice_from_parts(pairHeap, 8, 1);
  assert.equal(types.isProxy(rawPairSlice.$b), false);
  assert.throws(
    () => rt.byte_slice_ref(rawPairSlice),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.throws(
    () => rt.read_byte(rawPairSlice),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.throws(
    () => rt.write_byte(rawPairSlice, 1),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.equal(rt.unscale(rawPairSlice, 8, () => ({ a: 0, b: 0 })).$b, pairTyped.$b);
  rt.dealloc(rawPairSlice, 8, 4);
});

test("retyped alloc byte arithmetic, compiler-typed non-scalar copy/abort, and prefix polish (MIRES-008)", () => {
  // 1. Non-scalar retyped allocation: aligned unscale, ptr_eq/addr with bare heap aggregate,
  //    compiler-typed clone on copy/copy_nonoverlapping (owned deep clone vs &T direct rebind),
  //    and fail-closed misaligned/partial copy & write_bytes.
  const clonePair = ($e) => ({ a: $e.a, b: $e.b });
  const a = rt.alloc(32, 4);
  const p = rt.unscale(a, 8, () => ({ a: 0, b: 0 }), clonePair);
  rt._put(p.$b, 0, { a: 10, b: 11 }, true);
  rt._put(p.$b, 1, { a: 20, b: 21 }, true);
  rt._put(p.$b, 2, { a: 30, b: 31 }, true);
  const a1 = { $b: a.$b, $o: 8 };
  const p1 = rt.unscale(a1, 8, () => ({ a: 0, b: 0 }), clonePair);
  assert.equal(p1.$b, p.$b);
  assert.equal(p1.$o, 1);
  assert.equal(rt.ptr_eq(a1, p.$b[1]), true);
  assert.equal(rt.addr(p.$b[1], 1), rt.addr(a1, 1));
  const misalignedUnscale = rt.unscale({ $b: a.$b, $o: 4 }, 8, () => ({ a: 0, b: 0 }), clonePair);
  assert.equal(rt.addr(misalignedUnscale, 8), (rt.addr(p, 8) + 4) >>> 0);
  assert.throws(
    () => misalignedUnscale.$b[misalignedUnscale.$o],
    (err) => rt.is_abort(err) && /not a multiple of 8/.test(err.message),
  );

  // Aligned whole-element byte copy clones owned aggregates independently (including fresh dst
  // retype for MIR-GVN-folded Vec::with_capacity) and aborts on misaligned/partial copies.
  const b = rt.alloc(32, 4);
  rt.copy_nonoverlapping({ $b: b.$b, $o: 16 }, a1, 8);
  const pb = rt.unscale(b, 8, () => ({ a: 0, b: 0 }), clonePair);
  assert.deepEqual(pb.$b[2], { a: 20, b: 21 });
  pb.$b[2].a = 999;
  assert.equal(p.$b[1].a, 20);
  rt.copy({ $b: a.$b, $o: 16 }, a1, 16);
  p.$b[2].a = 888;
  assert.equal(p.$b[1].a, 20);
  assert.throws(
    () => rt.copy_nonoverlapping({ $b: b.$b, $o: 4 }, a1, 8),
    (err) => rt.is_abort(err),
  );
  assert.throws(
    () => rt.copy_nonoverlapping({ $b: b.$b, $o: 0 }, a1, 4),
    (err) => rt.is_abort(err),
  );

  // Non-indirect (&Pair / &u32) byte copies (cl omitted) rebind slots directly without
  // mutating borrowed referents or poisoning _boxes.
  const localP = { a: 42, b: 43 };
  const dummyP = { a: 7, b: 8 };
  const rSrc = rt.alloc(8, 4);
  const rSrcP = rt.unscale(rSrc, 4, null);
  rSrcP.$b[0] = localP;
  rSrcP.$b[1] = localP;
  const rDst = rt.alloc(8, 4);
  rt.copy_nonoverlapping(rDst, rSrc, 8);
  const rDstP = rt.unscale(rDst, 4, null);
  assert.equal(rDstP.$b[0], localP);
  assert.equal(rt.ptr_eq(localP, rDst), false);
  const stackRefs = [dummyP, dummyP];
  rt.copy_nonoverlapping(rt.scale({ $b: stackRefs, $o: 0 }, 4), rSrc, 8);
  assert.equal(stackRefs[0], localP);
  assert.equal(dummyP.a, 7);
  rt.dealloc(rSrc, 8, 4);
  rt.dealloc(rDst, 8, 4);

  // write_array(..., true) and convert_nv_block(..., clonePair) register owned aggregates in _boxes,
  // while non-indirect write_array (e.g. Vec<&Pair>) never registers borrowed referents.
  const wa = rt.alloc(16, 4);
  const wp = rt.unscale(wa, 8, () => ({ a: 0, b: 0 }), clonePair);
  rt.write_array({ $b: wp.$b, $o: 0, $w: 2 }, [{ a: 1, b: 2 }, { a: 3, b: 4 }], true);
  assert.equal(rt.ptr_eq({ $b: wa.$b, $o: 8 }, wp.$b[1]), true);
  assert.equal(rt.addr(wp.$b[1], 1), rt.addr({ $b: wa.$b, $o: 8 }, 1));

  // nv_box_track_arr registers elements without $es; erase_indirect must enrich the slot with $es
  // so addr() on an erased element agrees with a scaled byte pointer to the same element.
  const nvPairs = rt.nv_box_track_arr([{ a: 1, b: 2 }, { a: 3, b: 4 }]);
  const nvBase = { $b: nvPairs, $o: 0 };
  const nvScaled = rt.scale(nvBase, 8, clonePair, [[0, "a", 4], [4, "b", 4]]);
  const nvByte1 = { $b: nvScaled.$b, $o: nvScaled.$o + 8, $s: nvScaled.$s };
  const nvErased1 = rt.erase_indirect({ $b: nvPairs, $o: 1 }, 8);
  assert.equal(rt.ptr_eq(nvByte1, nvErased1), true);
  assert.equal(rt.addr(nvByte1, 1) >>> 0, rt.addr(nvErased1, 1) >>> 0);
  const borrowed = { a: 42, b: 43 };
  const ra = rt.alloc(8, 4);
  const rp = rt.unscale(ra, 4, () => 0);
  rt.write_array({ $b: rp.$b, $o: 0, $w: 2 }, [borrowed, borrowed]);
  assert.equal(rt.ptr_eq(borrowed, rp), false);
  rt.dealloc(wa, 16, 4);
  rt.dealloc(ra, 8, 4);

  // write_bytes(0) fails closed on both raw non-scalar alloc proxy and scaled non-scalar pointer.
  assert.throws(
    () => rt.write_bytes(a1, 0, 8),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.throws(
    () => rt.write_bytes({ $b: rt.scale(p, 8, clonePair).$b, $o: 8, $s: 8 }, 0, 8),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  rt.dealloc(a, 32, 4);
  rt.dealloc(b, 32, 4);

  // 2. Non-fresh scalar retype guard fires at both offset 0 and non-zero offsets on fromAlloc.
  const sa = rt.alloc(8, 2);
  const sp = rt.unscale_scalar(sa, 2, () => 0, "u16");
  sp.$b[0] = 11;
  sp.$b[1] = 22;
  assert.equal(rt.unscale_scalar({ $b: sa.$b, $o: 2 }, 2, () => 0, "u16").$o, 1);
  assert.throws(
    () => rt.unscale_scalar({ $b: sa.$b, $o: 0 }, 4, () => 0, "u32"),
    (err) => rt.is_abort(err) && /already holds 2-byte/.test(err.message),
  );
  assert.throws(
    () => rt.unscale_scalar({ $b: sa.$b, $o: 2 }, 4, () => 0, "u32"),
    (err) => rt.is_abort(err) && /already holds 2-byte/.test(err.message),
  );
  rt.dealloc(sa, 8, 2);

  // 3. align == 1 retyped allocations: byte offsets, ptr_eq on erased pointers, and thin offset-0 guard.
  const a1u16 = rt.alloc(8, 1);
  const p1u16 = rt.unscale_scalar(a1u16, 2, () => 0, "u16");
  p1u16.$b[0] = 11;
  p1u16.$b[1] = 22;
  p1u16.$b[2] = 33;
  assert.equal(rt.unscale_scalar({ $b: a1u16.$b, $o: 2 }, 2, () => 0, "u16").$o, 1);
  assert.equal(rt.ptr_eq({ $b: a1u16.$b, $o: 2 }, rt.erase({ $b: p1u16.$b, $o: 1 }, 2, "u16")), true);
  assert.throws(
    () => rt.thin({ $b: a1u16.$b, $o: 0 }, 4),
    (err) => rt.is_abort(err) && /already holds 2-byte/.test(err.message),
  );
  const s1u16 = rt.byte_slice_ref(rt.slice_from_parts({ $b: a1u16.$b, $o: 2 }, 4, 1));
  assert.deepEqual([s1u16.$b[2], s1u16.$b[3], s1u16.$b[4], s1u16.$b[5]], [22, 0, 33, 0]);
  rt.write_bytes({ $b: a1u16.$b, $o: 2 }, 0xab, 2);
  assert.equal(p1u16.$b[1], 0xabab);
  rt.dealloc(a1u16, 8, 1);

  // 4. Nested prefix retains outermost stride in _unwrap_view & ptr_cmp.
  const arr = [{ inner: { x: 1, y: 2 }, z: 3n }, { inner: { x: 0x11223344, y: 5 }, z: 9n }];
  const po = { $b: arr, $o: 1 };
  const pi = rt.prefix(po, "inner", 16);
  const px = rt.prefix(pi, "x", 8);
  const pbx = rt.scale_scalar(px, 4, "u32");
  assert.equal(rt.addr(pbx, 1), rt.addr(po, 16));
  assert.equal(rt.addr(pbx, 1), rt.addr(px, 4));
  assert.equal(rt.ptr_eq(pbx, px), true);
  assert.equal(rt.ptr_cmp(rt.prefix(rt.prefix({ $b: arr, $o: 0 }, "inner", 16), "x", 8), px, 4), -1);

  // 5. Prefix byte view cache does not mutate direct field byte view entry.
  const w = { a: 0xdeadbeef, b: 0x12345678 };
  const pf = rt.scale_scalar({ $b: w, $o: "a" }, 4, "u32");
  const addrBefore = rt.addr(pf, 1);
  const pp = rt.scale_scalar(rt.prefix(rt.box(w), "a", 8), 4, "u32");
  assert.equal(rt.addr(pf, 1), addrBefore);
  assert.equal(rt.addr(pp, 1), rt.addr(rt.box(w), 8));
  assert.notEqual(pf.$b, pp.$b);

  // 6. ptr_eq on empty slice built from scaled non-scalar pointer preserves $s and equality.
  const nsBuf = [{ a: 1, b: 2 }, { a: 3, b: 4 }];
  const nsScaled = rt.scale({ $b: nsBuf, $o: 1 }, 8);
  const nsSlice = rt.slice_from_parts(nsScaled, 0, 1);
  assert.equal(rt.ptr_eq(nsScaled, nsSlice), true);
  assert.equal(rt.ptr_eq(nsScaled, { $b: nsBuf, $o: 1 }), true);

  // 7. ptr_eq + thin roundtrip for wider scalars (stack, heap align > 1, heap align == 1).
  const stk32 = [10, 20, 30, 40];
  const sp1 = { $b: stk32, $o: 1 };
  const sp1Rt = rt.thin(rt.erase(sp1, 4, "u32"), 4);
  assert.equal(sp1Rt.$es, undefined);
  assert.equal(rt.ptr_eq(sp1, sp1Rt), true);
  assert.equal(rt.ptr_eq(sp1, rt.erase(sp1, 4, "u32")), true);
  const hp16 = rt.alloc(8, 2);
  const hp16T = rt.unscale_scalar(hp16, 2, () => 0, "u16");
  const hp16One = { $b: hp16T.$b, $o: 1 };
  assert.equal(rt.ptr_eq(hp16One, rt.thin(rt.erase(hp16One, 2, "u16"), 2)), true);
  assert.equal(rt.ptr_eq(hp16One, rt.erase(hp16One, 2, "u16")), true);
  rt.dealloc(hp16, 8, 2);
  const hp16A1 = rt.alloc(8, 1);
  const hp16A1T = rt.unscale_scalar(hp16A1, 2, () => 0, "u16");
  const hp16A1One = { $b: hp16A1T.$b, $o: 1 };
  assert.equal(rt.ptr_eq(hp16A1One, rt.thin(rt.erase(hp16A1One, 2, "u16"), 2)), true);
  rt.dealloc(hp16A1, 8, 1);

  // 8. Prefix byte-copy fails closed both directly ($pv present) and after .add(0) ($pv dropped).
  const prefScaled = rt.scale(rt.prefix({ $b: arr, $o: 0 }, "inner", 16), 8, clonePair);
  const prefDropPv = { $b: prefScaled.$b, $o: 0, $s: prefScaled.$s };
  const dstInner = rt.scale({ $b: [{ x: 0, y: 0 }], $o: 0 }, 8, clonePair);
  assert.throws(
    () => rt.copy_nonoverlapping(dstInner, prefScaled, 8),
    (err) => rt.is_abort(err) && /prefix/.test(err.message),
  );
  assert.throws(
    () => rt.copy_nonoverlapping(dstInner, prefDropPv, 8),
    (err) => rt.is_abort(err) && /prefix/.test(err.message),
  );

  // 9. _uninit_blocks source (GVN-folded unscale_uninit) copies cleanly into non-scalar byte view.
  const rawMu = new Array(16);
  const pMu = rt.unscale_uninit({ $b: rawMu, $o: 0 }, 8, () => ({ a: 0, b: 0 }), clonePair);
  pMu.$b[0] = { a: 31, b: 32 };
  const dstMuArr = [undefined, undefined];
  rt.copy_nonoverlapping(rt.scale({ $b: dstMuArr, $o: 0 }, 8, clonePair), { $b: rawMu, $o: 0 }, 16);
  dstMuArr[0].a = 666;
  assert.equal(pMu.$b[0].a, 31);
  assert.equal(dstMuArr[1], undefined);
});

test("provenance-free slice addresses preserve addr, ptr_is_null, and ptr_eq", () => {
  const dangling = rt.slice_from_parts(4, 0);
  assert.equal(rt.addr(dangling, 4), 4);
  assert.equal(rt.ptr_is_null(dangling, 4), false);
  assert.equal(rt.ptr_eq(dangling, 4), true);
  assert.equal(rt.ptr_eq(4, dangling), true);
  assert.equal(rt.ptr_eq(dangling, 8), false);

  const custom = rt.slice_from_parts(4096, 5);
  assert.deepEqual(custom, { $b: 4096, $o: 0, $l: 5 });
  assert.equal(rt.addr(custom, 4), 4096);
  assert.equal(rt.addr(rt.offset(custom, 2, 4), 4), 4104);
  assert.equal(rt.ptr_is_null(custom, 4), false);
  assert.equal(rt.ptr_eq(custom, 4096), true);
  assert.equal(rt.ptr_eq(4096, custom), true);
  assert.equal(rt.ptr_eq(custom, 8192), false);

  const nul = rt.slice_from_parts(0, 0);
  assert.deepEqual(nul, { $b: 0, $o: 0, $l: 0 });
  assert.equal(rt.addr(nul, 4), 0);
  assert.equal(rt.ptr_is_null(nul, 4), true);
  assert.equal(rt.ptr_eq(nul, 0), true);
  assert.equal(rt.ptr_eq(0, nul), true);

  // `unwindow_slice` on bare dangling/custom addresses (`Box::<[T]>::default()` unsizing).
  const unwDangling = rt.unwindow_slice(4, 0);
  assert.equal(unwDangling.$l, 0);
  assert.equal(rt.addr(unwDangling, 4), 4);
  assert.equal(rt.ptr_eq(unwDangling, dangling), true);
  assert.equal(rt.ptr_eq(unwDangling, 4), true);
  const unwCustom = rt.unwindow_slice(4096, 0);
  assert.deepEqual(unwCustom, { $b: 4096, $o: 0, $l: 0 });

  // `scale_scalar` / `scale` / `thin` / `offset` / `unscale` / `slice_from_parts` on bare-address
  // and dangling slices return bare numeric addresses and agree across `ptr_eq`, `ptr_cmp`, `addr`.
  const scaledCustom = rt.scale_scalar(custom, 4, "u32", false);
  assert.equal(scaledCustom, 4096);
  assert.equal(rt.addr(scaledCustom, 1), 4096);
  assert.equal(rt.ptr_is_null(scaledCustom, 1), false);
  assert.equal(rt.ptr_eq(scaledCustom, custom), true);
  assert.deepEqual(rt.slice_from_parts(scaledCustom, 5, 1), { $b: 4096, $o: 0, $l: 5 });
  assert.equal(rt.unscale(scaledCustom, 4, null), 4096);
  assert.equal(rt.unscale_scalar(scaledCustom, 4, null, "u32"), 4096);
  assert.equal(rt.unscale_scalar(custom, 4, null, "u32"), 4096);
  const scaledNull = rt.scale_scalar(nul, 4, "u32", false);
  assert.equal(scaledNull, 0);
  assert.equal(rt.addr(scaledNull, 1), 0);
  assert.equal(rt.ptr_is_null(scaledNull, 1), true);
  assert.equal(rt.scale(custom, 8), 4096);
  assert.equal(rt.scale(nul, 8), 0);
  assert.equal(rt.thin(rt.erase(custom, 4, "u32"), 1, false), 4096);
  assert.equal(rt.thin(rt.erase(custom, 8), 1, false), 4096);
  assert.deepEqual(rt.slice_from_parts(rt.erase(custom, 4, "u32"), 0, 1), {
    $b: 4096,
    $o: 0,
    $l: 0,
  });

  // Dangling byte views (`scale_scalar` / `scale` over `_dangling`) compare equal to bare numbers
  // and bare ZST slice objects `{ $b: 4, $o: 0, $l: 0 }`.
  const danglingU8 = rt.scale_scalar(dangling, 4, "u32", false);
  assert.equal(rt.addr(danglingU8, 1), 4);
  assert.equal(rt.ptr_eq(danglingU8, 4), true);
  assert.equal(rt.ptr_eq(4, danglingU8), true);
  assert.equal(rt.ptr_eq(danglingU8, dangling), true);
  assert.equal(rt.ptr_eq({ $b: 4, $o: 0, $l: 0 }, dangling), true);
  assert.equal(rt.ptr_eq({ $b: 4, $o: 0, $l: 0 }, danglingU8), true);
  assert.equal(rt.ptr_eq(rt.scale(dangling, 8), 4), true);

  // Offset bare-address slices preserve exact 32-bit addresses, `ptr_eq`, and `ptr_cmp` ordering.
  const customOff2 = rt.offset(custom, 2, 4);
  assert.equal(customOff2, 4104);
  assert.equal(rt.ptr_eq(customOff2, 4104), true);
  assert.equal(rt.ptr_eq(customOff2, rt.slice_from_parts(4104, 3)), true);
  assert.equal(rt.ptr_cmp(rt.offset(custom, 1, 4), rt.offset(scaledCustom, 2, 1), 1), 1);
  assert.equal(rt.ptr_cmp({ $b: 4096, $o: 1, $es: 4 }, { $b: 4096, $o: 2, $s: 4 }, 1), 1);
  const huge = rt.slice_from_parts(0xfffffff0, 0);
  assert.equal(rt.addr(huge, 1), 0xfffffff0);
  assert.equal(rt.ptr_cmp(huge, 4096, 1), 1);
  const hugeOff16 = rt.offset(huge, 16, 1);
  assert.equal(hugeOff16, 0);
  assert.equal(rt.addr(hugeOff16, 1), 0);
  assert.equal(rt.ptr_is_null(hugeOff16, 1), true);

  // Poisoned offset-from-address records still throw in ptr_eq even when compared to a number.
  assert.throws(
    () => rt.ptr_eq({ $b: undefined, $o: NaN }, 4),
    (err) => rt.is_abort(err),
  );
  assert.throws(
    () => rt.ptr_eq(4, { $b: undefined, $o: NaN }),
    (err) => rt.is_abort(err),
  );
});

test("slice_ptr_cmp and fat_ptr_cmp order by data address first and tie-break by metadata", () => {
  // 1. Dangling ZST slices with equal address and unequal length (`slice_order.rs`).
  const zstShort = rt.slice_from_parts(1, 1);
  const zstLong = rt.slice_from_parts(1, 2);
  assert.equal(rt.slice_ptr_eq(zstShort, zstLong), false);
  assert.equal(rt.slice_ptr_cmp(zstShort, zstLong, 0), -1);
  assert.equal(rt.slice_ptr_cmp(zstLong, zstShort, 0), 1);
  assert.equal(rt.slice_ptr_cmp(zstShort, rt.slice_from_parts(1, 1), 0), 0);

  // 2. Non-ZST slices: equal addr + unequal len, unequal addr + reversed len.
  const arr = [10, 20, 30, 40];
  const s01 = { $b: arr, $o: 0, $l: 1 };
  const s02 = { $b: arr, $o: 0, $l: 2 };
  const s11 = { $b: arr, $o: 1, $l: 1 };
  const s03 = { $b: arr, $o: 0, $l: 3 };
  assert.equal(rt.slice_ptr_cmp(s01, s02, 4), -1);
  assert.equal(rt.slice_ptr_cmp(s02, s01, 4), 1);
  assert.equal(rt.slice_ptr_cmp(s11, s03, 4), 1);
  assert.equal(rt.slice_ptr_cmp(s03, s11, 4), -1);
  // Bare-address slice matching s11's synthetic address tie-breaks by length using elem size 4.
  const s11Addr = rt.addr(s11, 4);
  const s11BareLong = rt.slice_from_parts(s11Addr, 5);
  assert.equal(rt.slice_ptr_cmp(s11, s11BareLong, 4), -1);
  assert.equal(rt.slice_ptr_cmp(s11BareLong, s11, 4), 1);

  // 3. `*const str` / `*mut str` byte slices (elem size 1).
  const bytes = new Uint8Array([104, 101, 108, 108, 111]);
  const strShort = { $b: bytes, $o: 0, $l: 2 };
  const strLong = { $b: bytes, $o: 0, $l: 4 };
  const strTail = { $b: bytes, $o: 1, $l: 1 };
  assert.equal(rt.slice_ptr_cmp(strShort, strLong, 1), -1);
  assert.equal(rt.slice_ptr_cmp(strLong, strShort, 1), 1);
  assert.equal(rt.slice_ptr_cmp(strTail, strLong, 1), 1);
  assert.equal(rt.slice_ptr_cmp(strLong, strTail, 1), -1);

  // 4. `*const dyn Trait`: equal data ptr with same & distinct vtables, antisymmetry & total order.
  const objA = { x: 1 };
  const objB = { x: 2 };
  const vtable1 = [() => {}, 4, 4, () => 1];
  const vtable2 = [() => {}, 4, 4, () => 2];
  const dynList = [
    { $p: objA, $m: vtable1 },
    { $p: objA, $m: vtable2 },
    { $p: objB, $m: vtable1 },
    { $p: objB, $m: vtable2 },
    { $p: undefined, $m: vtable1 },
    { $p: undefined, $m: vtable2 },
  ];
  for (let i = 0; i < dynList.length; i++) {
    assert.equal(rt.fat_ptr_cmp(dynList[i], dynList[i], 1), 0);
    for (let j = 0; j < dynList.length; j++) {
      const ab = rt.fat_ptr_cmp(dynList[i], dynList[j], 1);
      const ba = rt.fat_ptr_cmp(dynList[j], dynList[i], 1);
      const eq = rt.fat_ptr_eq(dynList[i], dynList[j]);
      assert.equal(ab, ba === 0 ? 0 : -ba);
      assert.equal(eq, ab === 0);
      assert.equal(ab === 0, i === j);
    }
  }

  // 5. Unsized struct tail `{ $p, $m: len }`.
  const slot = { $b: [{ hdr: 1 }], $o: 0 };
  const tail1 = { $p: slot, $m: 1 };
  const tail3 = { $p: slot, $m: 3 };
  assert.equal(rt.fat_ptr_cmp(tail1, tail3, 1), -1);
  assert.equal(rt.fat_ptr_cmp(tail3, tail1, 1), 1);
  assert.equal(rt.fat_ptr_cmp(tail1, { $p: slot, $m: 1 }, 1), 0);
});

test("ordinary Vec/Box allocs stay Proxy-free and minimal-shim excludes byte-view machinery", () => {
  // 1. Runtime: alloc, alloc_zeroed, unscale, unscale_scalar, realloc, slice_from_parts,
  //    convert_nv_block, and dealloc never allocate a Proxy.
  for (const [size, align, es, kind] of [
    [16, 4, 4, "u32"],
    [32, 8, 8, null],
    [8, 1, 2, "u16"],
  ]) {
    const a = rt.alloc(size, align);
    assert.equal(types.isProxy(a.$b), false);
    const addrBefore = rt.addr(a, 1);
    const sRaw = rt.slice_from_parts(a, size, 1);
    assert.equal(types.isProxy(sRaw.$b), false);
    const p = kind ? rt.unscale_scalar(a, es, () => 0, kind) : rt.unscale(a, es, () => ({ x: 0 }));
    assert.equal(types.isProxy(p.$b), false);
    assert.equal(rt.addr(p, es), addrBefore);
    assert.equal(rt.addr(a, 1), addrBefore);
    assert.equal(rt.ptr_eq(a, p), true);
    const g = rt.realloc(a, size, align, size * 2);
    assert.equal(types.isProxy(g.$b), false);
    const gRaw = rt.slice_from_parts(g, size * 2, 1);
    assert.equal(types.isProxy(gRaw.$b), false);
    assert.equal(rt._byte_view_of.has(a.$b), false);
    assert.equal(rt._byte_view_of.has(p.$b), false);
    rt.dealloc(g, size * 2, align);
    assert.throws(() => rt.read_byte(a), (err) => rt.is_abort(err) && /freed/.test(err.message));
  }

  // 2. Static minimal-shim extraction: plain Vec<u8>/Vec<u32>/Vec<Struct> programs exclude
  //    all byte-view helpers and constant-fold `$rt__bv = null` in module mode.
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const plainDirect = [
    "alloc", "alloc_zeroed", "realloc", "dealloc", "unscale", "unscale_scalar",
    "slice_from_parts", "byte_slice_ref", "copy", "copy_nonoverlapping",
    "write_bytes", "compare_bytes", "ptr_eq", "ptr_is_null", "addr", "scale",
  ];
  const plain = minimalShim([], shimSource, { module: true, direct: plainDirect });
  for (const forbidden of [
    "_bv_enable", "_byte_view", "_byte_load", "_byte_store",
    "_byte_views", "_prefix_byte_views", "_byte_view_of",
    "_prep_copy", "_unwrap_view", "_alloc_byte_proxy", "_non_scalar_byte_view",
  ]) {
    assert.equal(plain.names.includes(forbidden), false, `plain shim must not include ${forbidden}`);
  }
  assert.match(plain.source, /const \$rt__bv = null;/);

  // Programs that create wide byte views pull `_bv_enable` and the lazy byte-view helpers,
  // while raw byte reads/writes handle plain and retyped buffers directly without `_bv_enable`.
  for (const trigger of ["scale_scalar", "byte_sign", "pod_byte_view", "pod_unbyte_view"]) {
    const withBv = minimalShim([], shimSource, { module: true, direct: ["alloc", trigger] });
    assert.equal(withBv.names.includes("_bv_enable"), true, `${trigger} must pull _bv_enable`);
    assert.equal(withBv.names.includes("_byte_view"), true, `${trigger} must pull _byte_view`);
    assert.match(withBv.source, /(?:let|var) \$rt__bv = null;/);
  }
  for (const reader of ["read_byte", "write_byte", "read_byte_at", "write_byte_at"]) {
    const noBv = minimalShim([], shimSource, { module: true, direct: ["alloc", reader] });
    assert.equal(noBv.names.includes("_bv_enable"), false, `${reader} must NOT pull _bv_enable`);
    assert.equal(noBv.names.includes("_byte_view"), false, `${reader} must NOT pull _byte_view`);
  }
});

test("minimal-shim ptr_eq/addr (_bv === null), scaled realloc non-scalar abort, and post-retype byte_slice_ref", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");

  // 1. Minimal shim with _bv === null: ptr_eq and addr unwrap _boxes and _scalar_view_of,
  //    and wide heap blocks retype in-place (zero-allocation unscale, single array) without
  //    pulling _bv_enable or _byte_view.
  const minDirect = [
    "alloc", "realloc", "dealloc", "scale", "unscale", "unscale_scalar", "box",
    "ptr_eq", "addr", "slice_from_parts", "byte_slice_ref", "compare_bytes",
    "slice_sort_val", "slice_sort_ind", "is_abort",
  ];
  const min = minimalShim([], shimSource, { direct: minDirect });
  assert.equal(min.names.includes("_bv_enable"), false, "minimal shim must exclude _bv_enable");
  assert.equal(min.names.includes("_byte_view"), false, "minimal shim must exclude _byte_view");
  const ctx = { console };
  vm.runInNewContext(min.source, ctx);
  const mrt = ctx.__rt;
  assert.equal(mrt._bv, null);

  // _boxes: raw slot vs bare object reference (Box<Pair> -> Box<dyn Trait>)
  const pair = { a: 1, b: 2 };
  const boxed = mrt.box(pair);
  assert.equal(mrt.ptr_eq(boxed, pair), true);
  assert.equal(mrt.ptr_eq(pair, boxed), true);
  assert.equal(mrt.addr(boxed, 8), mrt.addr(pair, 8));

  // _scalar_view_of: [u8]::align_to::<u32>() scalar view vs underlying byte buffer
  const bytes = [1, 2, 3, 4, 5, 6, 7, 8];
  const sv = mrt.unscale_scalar({ $b: bytes, $o: 0 }, 4, () => 0, "u32");
  assert.equal(mrt.ptr_eq({ $b: bytes, $o: 0 }, sv), true);
  assert.equal(mrt.ptr_eq({ $b: bytes, $o: 4 }, { $b: sv.$b, $o: 1 }), true);
  assert.equal(mrt.ptr_eq({ $b: bytes, $o: 1 }, sv), false);

  // In-place retype when _bv === null: zero-allocation unscale + _bytes compare_bytes + realloc + dealloc
  const raw = mrt.alloc(16, 4);
  const typed = mrt.unscale_scalar(raw, 4, () => 0, "u32");
  assert.equal(typed, raw, "in-place retype when _bv === null must return the same slot");
  assert.equal(mrt.unscale(raw, 4), raw, "subsequent unscale when _bv === null must not allocate");
  assert.equal(typed.$b.length, 4);
  typed.$b[0] = 10; typed.$b[1] = 20; typed.$b[2] = 30; typed.$b[3] = 40;
  assert.equal(mrt.ptr_eq(raw, typed), true);
  assert.equal(mrt.ptr_eq({ $b: typed.$b, $o: 4, $s: 4 }, { $b: typed.$b, $o: 1 }), true);
  assert.equal(mrt.ptr_eq({ $b: typed.$b, $o: 2, $s: 4 }, typed), false);
  // GVN-folded RawVecInner pointer (`raw`, no `.$s`) compared against a scaled slice of u32s
  const scaledOther = mrt.scale({ $b: [10, 20, 30, 40], $o: 0 }, 4);
  assert.equal(mrt.compare_bytes(raw, scaledOther, 16), 0);
  const scaledDiff = mrt.scale({ $b: [10, 20, 99, 40], $o: 0 }, 4);
  assert.notEqual(mrt.compare_bytes(raw, scaledDiff, 16), 0);
  // Scaled realloc under _bv === null keeps single in-place array
  const grownMin = mrt.realloc(mrt.scale(typed, 4), 16, 4, 32);
  assert.equal(grownMin.$b, typed.$b);
  assert.equal(grownMin.$b.length, 8);
  assert.equal(mrt.unscale(grownMin, 4), grownMin);
  mrt.dealloc(grownMin, 32, 4);
  assert.throws(() => mrt.unscale(grownMin, 4), (err) => mrt.is_abort(err));
  // slice_sort fast paths: len=2, len=16, len=40 (stability + panic safety)
  const s2 = [9, 2];
  mrt.slice_sort_val(s2, 0, 2, null, (_c, a, b) => a.$b[a.$o] < b.$b[b.$o]);
  assert.deepEqual(s2, [2, 9]);
  const s40 = Array.from({ length: 40 }, (_, i) => ({ k: (40 - i) % 7, id: i }));
  mrt.slice_sort_ind(s40, 0, 40, null, (_c, a, b) => a.k < b.k);
  for (let i = 1; i < 40; i++) {
    assert.ok(s40[i - 1].k < s40[i].k || (s40[i - 1].k === s40[i].k && s40[i - 1].id < s40[i].id));
  }
  const sThrow = [3, 1, 2];
  assert.throws(() => mrt.slice_sort_val(sThrow, 0, 3, null, () => { throw new Error("boom"); }));
  assert.deepEqual(sThrow, [3, 1, 2]);

  // 1b. Full shim (_bv !== null): two-array raw vs typed block ptr_eq
  const fullRaw = rt.alloc(16, 4);
  const fullTyped = rt.unscale_scalar(fullRaw, 4, () => 0, "u32");
  assert.notEqual(fullRaw.$b, fullTyped.$b);
  assert.equal(rt.ptr_eq(fullRaw, fullTyped), true);
  assert.equal(rt.ptr_eq({ $b: fullRaw.$b, $o: 4 }, { $b: fullTyped.$b, $o: 1 }), true);
  assert.equal(rt.ptr_eq({ $b: fullRaw.$b, $o: 2 }, fullTyped), false);
  rt.dealloc(fullRaw, 16, 4);

  // 2. Full shim: realloc on a scaled non-scalar pointer MUST preserve `.$s` so reading/slicing
  //    or writing bytes through the grown pointer still aborts fail-closed.
  const nsRaw = rt.alloc(8, 4);
  const nsTyped = rt.unscale(nsRaw, 8, () => ({ a: 0, b: 0 }));
  nsTyped.$b[0] = { a: 11, b: 22 };
  const scaled = rt.scale(nsTyped, 8);
  assert.equal(scaled.$s, 8);
  const grown = rt.realloc(scaled, 8, 4, 16);
  assert.equal(rt.ptr_eq(grown, nsTyped), true);
  assert.equal(types.isProxy(rt.slice_from_parts(grown, 16, 1).$b), false);
  assert.throws(
    () => rt.read_byte(grown),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.throws(
    () => rt.byte_slice_ref(rt.slice_from_parts(grown, 8, 1)),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  assert.throws(
    () => rt.write_bytes(grown, 0xaa, 4),
    (err) => rt.is_abort(err) && /non-scalar/.test(err.message),
  );
  rt.dealloc(grown, 16, 4);

  // 3. Full shim: slice_from_parts on post-retype scalar raw stays Proxy-free, while
  //    byte_slice_ref materializes the aliasing byte view (and aborts on non-scalar raw).
  const scRaw = rt.alloc(8, 4);
  const scTyped = rt.unscale_scalar(scRaw, 4, () => 0, "u32");
  scTyped.$b[0] = 0x11223344;
  const rawSlice = rt.slice_from_parts(scRaw, 4, 1);
  assert.equal(types.isProxy(rawSlice.$b), false);
  const refSlice = rt.byte_slice_ref(rawSlice);
  assert.equal(refSlice.$b[refSlice.$o], 0x44);
  assert.equal(refSlice.$b[refSlice.$o + 1], 0x33);
  refSlice.$b[refSlice.$o + 1] = 0x99;
  assert.equal(scTyped.$b[0], 0x11229944);
  rt.dealloc(scRaw, 8, 4);
});

test("slice_sort is spec-stable, updates _boxes on heap blocks, preserves buf on throw, and handles _bsub_* propagation + bstr case mapping", () => {
  // 1. Stability & subslice offset on direct elements
  const direct = [99, 3, 1, 2, 1, 0, -5];
  rt.slice_sort_val(direct, 1, 5, undefined, (_ctx, a, b) => a.$b[a.$o] < b.$b[b.$o]);
  assert.deepEqual(direct, [99, 0, 1, 1, 2, 3, -5]);

  // 2. Stability & _boxes tracking on indirect heap block objects
  const raw = rt.alloc(32, 8);
  const typed = rt.unscale(raw, 8, () => ({ k: 0, id: 0 }));
  const objs = [
    { k: 2, id: 1 },
    { k: 1, id: 2 },
    { k: 2, id: 3 },
    { k: 0, id: 4 },
  ];
  for (let i = 0; i < 4; i++) {
    typed.$b[i] = objs[i];
    rt._boxes.set(objs[i], { $b: typed.$b, $o: i });
  }
  rt.slice_sort_ind(typed.$b, 0, 4, undefined, (_ctx, a, b) => a.k < b.k);
  assert.deepEqual(typed.$b.map((o) => o.id), [4, 2, 1, 3]);
  for (let i = 0; i < 4; i++) {
    const slot = rt._boxes.get(typed.$b[i]);
    assert.equal(slot.$b, typed.$b);
    assert.equal(slot.$o, i);
  }
  rt.dealloc(raw, 32, 8);

  // 3. Throwing comparator leaves buf as a valid permutation with interior mutations preserved
  const items = [{ k: 3, seen: 0 }, { k: 1, seen: 0 }, { k: 2, seen: 0 }];
  const itemsSnap = items.slice();
  let calls = 0;
  assert.throws(() => {
    rt.slice_sort_ind(
      items,
      0,
      3,
      undefined,
      (_ctx, a, b) => {
        a.seen += 1;
        b.seen += 1;
        calls += 1;
        if (calls === 2) throw new Error("cmp-throw");
        return a.k < b.k;
      });
  }, /cmp-throw/);
  assert.deepEqual(items.map((x) => x.k).sort((a, b) => a - b), [1, 2, 3]);
  assert.equal(new Set(items).size, 3);
  for (const el of itemsSnap) assert.ok(items.includes(el));
  assert.equal(items.reduce((acc, x) => acc + x.seen, 0), 4);

  // 4. _bsub_* parent-slice propagation in bstr_get / bstr_get_from / bstr_get_to
  const base = "abcdefghij".repeat(20); // 200 bytes > 64
  const baseView = rt.bstr_bytes(base);
  const tail1 = rt.bstr_get_from(base, 17);
  const view1 = rt.bstr_bytes(tail1);
  assert.equal(view1.$b, baseView.$b);
  assert.equal(view1.$o, 17);
  assert.equal(view1.$l, 183);
  const mid = rt.bstr_get(tail1, 10, 120);
  const view2 = rt.bstr_bytes(mid);
  assert.equal(view2.$b, baseView.$b);
  assert.equal(view2.$o, 27);
  assert.equal(view2.$l, 110);
  const head = rt.bstr_get_to(mid, 90);
  const view3 = rt.bstr_bytes(head);
  assert.equal(view3.$b, baseView.$b);
  assert.equal(view3.$o, 27);
  assert.equal(view3.$l, 90);

  // 5. minimal-shim tree-shaking: bstr_get alone does NOT pull _bstr_memo
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const getOnly = minimalShim([], shimSrc, { direct: ["bstr_get_from", "bstr_get", "bstr_get_to"] });
  assert.equal(getOnly.source.includes("_bstr_memo"), false);
  assert.equal(getOnly.source.includes("_bstr_sub_propagate"), false);

  // 6. bstr_to_lowercase / bstr_to_uppercase (ASCII fast path + Greek Final Sigma)
  assert.equal(rt.bstr_to_lowercase("Hello WORLD 123"), "hello world 123");
  assert.equal(rt.bstr_to_uppercase("Hello world 123"), "HELLO WORLD 123");
  assert.equal(rt.bstr_out(rt.bstr_to_lowercase(rt.bstr_in("ΟΣ ΟΣΑ Σ"))), "ος οσα σ");
  assert.equal(rt.bstr_out(rt.bstr_to_uppercase(rt.bstr_in("tschüß"))), "TSCHÜSS");
});

test("TypedArray/NativeVec helpers, _element_view_of elision, ptr_eq same-buf fast path, and 2-slot _blk_get", async () => {
  // 1. minimal-shim elides _element_view_of when _element_view is unreachable
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const minNoEv = minimalShim([], shimSrc, {
    module: true,
    direct: ["alloc", "dealloc", "ptr_eq", "addr", "offset_from", "overwrite", "unscale_scalar"],
  });
  assert.equal(minNoEv.source.includes("const $rt__element_view_of = null;"), true);
  assert.equal(minNoEv.source.includes("_tv_ctors"), false);
  const mrt = await import(`data:text/javascript;base64,${Buffer.from(minNoEv.source).toString("base64")}`);
  const a = mrt.alloc(16, 4);
  const b = mrt.alloc(16, 4);
  mrt.unscale_scalar(a, 4, () => 0, "u32");
  mrt.unscale_scalar(b, 4, () => 0, "u32");
  assert.equal(mrt.ptr_eq({ $b: a.$b, $o: 1 }, { $b: a.$b, $o: 1 }), true);
  assert.equal(mrt.ptr_eq({ $b: a.$b, $o: 1 }, { $b: a.$b, $o: 2 }), false);
  assert.equal(mrt.ptr_eq({ $b: a.$b, $o: 0 }, { $b: b.$b, $o: 0 }), false);
  // Alternating lookups hit 2-slot _blk_get cache without corruption
  assert.equal(mrt.offset_from({ $b: a.$b, $o: 3 }, { $b: a.$b, $o: 1 }, 4), 2);
  assert.equal(mrt.offset_from({ $b: b.$b, $o: 2 }, { $b: b.$b, $o: 0 }, 4), 2);
  mrt.dealloc(a, 16, 4);
  mrt.dealloc(b, 16, 4);

  // 2. offset_from / copy / write_bytes on TypedArray buffers & boxed aggregate elements
  const dstBuf = new Uint8Array([1, 1, 2, 2, 2, 9, 8, 5, 6]);
  assert.equal(rt.offset_from({ $b: dstBuf, $o: 5 }, { $b: dstBuf, $o: 2 }, 1), 3);
  const aggItems = [{ k: 0 }, { k: 1 }, { k: 2 }, { k: 3 }];
  const aggBase = { $b: aggItems, $o: 1 };
  const aggBoxed = rt.box(aggItems[3]);
  assert.equal(rt.offset_from(aggBoxed, aggBase), 2);
  assert.equal(rt.offset_from(aggBase, aggBoxed), -2);
  const dst2 = new Uint8Array(4);
  rt.copy({ $b: dst2, $o: 0 }, { $b: dstBuf, $o: 5 }, 4);
  assert.deepEqual(Array.from(dst2), [9, 8, 5, 6]);
  rt.copy({ $b: dst2, $o: 1 }, { $b: dst2, $o: 0 }, 3);
  assert.deepEqual(Array.from(dst2), [9, 9, 8, 5]);
  rt.write_bytes({ $b: dst2, $o: 1 }, 0xab, 2);
  assert.deepEqual(Array.from(dst2), [9, 0xab, 0xab, 5]);

  // 3. Wave 4 runtime helpers: map_values, u8array_into_bytes fast path
  const m = new Map([["a", [10]], ["b", [20]]]);
  assert.deepEqual(rt.map_values(m), { $b: [[10], [20]], $o: 0, $l: 2 });
  const sub = new Uint8Array([9, 1, 2, 3, 9]).subarray(1, 4);
  const taDst = new Uint8Array([0, 0, 0, 0, 0]);
  rt.u8array_into_bytes(sub, { $b: taDst, $o: 1, $l: 3 });
  assert.deepEqual(Array.from(taDst), [0, 1, 2, 3, 0]);
  const arrDst = [0, 0, 0, 0, 0];
  rt.u8array_into_bytes(sub, { $b: arrDst, $o: 1, $l: 3 });
  assert.deepEqual(arrDst, [0, 1, 2, 3, 0]);
});

test("Phase 1B monomorphic TypedArray helpers, packed zeroed arrays, 32-elem copy fast path, and minimal-shim tree-shaking", async () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const kinds = [
    ["u8", Uint8Array, 0, 8, 2147483647],
    ["i8", Int8Array, 1, 8, 2147483647],
    ["u16", Uint16Array, 2, 4, 1073741823],
    ["i16", Int16Array, 3, 4, 1073741823],
    ["u32", Uint32Array, 4, 4, 536870911],
    ["i32", Int32Array, 5, 4, 536870911],
    ["f32", Float32Array, 6, 4, 536870911],
    ["f64", Float64Array, 7, 4, 268435455],
  ];

  // 1. All 8 monomorphic TypedArray constructors, zeroed, grow, and reserve helpers
  for (const [suffix, Ctor, k, minCap, maxElems] of kinds) {
    const emptyCap = rt[`nv_with_cap_${suffix}`](0, maxElems);
    assert.equal(emptyCap.buf, rt._nv_et(k));
    assert.equal(emptyCap.len, 0);

    const withCap = rt[`nv_with_cap_${suffix}`](6, maxElems);
    assert.equal(withCap.buf instanceof Ctor, true);
    assert.equal(withCap.buf.length, 6);
    assert.equal(withCap.len, 0);
    assert.throws(
      () => rt[`nv_with_cap_${suffix}`](maxElems + 1, maxElems),
      (e) => rt.is_panic(e) && !rt.is_abort(e) && /capacity overflow/.test(e.message),
    );

    const emptyZ = rt[`nv_zeroed_${suffix}`](0, maxElems);
    assert.equal(emptyZ.buf, rt._nv_et(k));
    assert.equal(emptyZ.len, 0);

    const zeroed = rt[`nv_zeroed_${suffix}`](5, maxElems);
    assert.equal(zeroed.buf instanceof Ctor, true);
    assert.equal(zeroed.buf.length, 5);
    assert.equal(zeroed.len, 5);
    assert.deepEqual(Array.from(zeroed.buf), [0, 0, 0, 0, 0]);
    assert.throws(
      () => rt[`nv_zeroed_${suffix}`](maxElems + 1, maxElems),
      (e) => rt.is_panic(e) && !rt.is_abort(e) && /capacity overflow/.test(e.message),
    );

    // Grow from empty -> minCap -> 2 * minCap
    const vg = { buf: rt._nv_et(k), len: 0 };
    rt[`nv_grow_${suffix}`](vg, minCap, maxElems);
    assert.equal(vg.buf instanceof Ctor, true);
    assert.equal(vg.buf.length, minCap);
    for (let i = 0; i < minCap; i++) vg.buf[i] = i + 1;
    rt[`nv_grow_${suffix}`](vg, minCap, maxElems);
    assert.equal(vg.buf.length, minCap * 2);
    for (let i = 0; i < minCap; i++) assert.equal(vg.buf[i], i + 1);
    assert.throws(
      () => rt[`nv_grow_${suffix}`](vg, minCap, vg.buf.length),
      (e) => rt.is_panic(e) && !rt.is_abort(e) && /capacity overflow/.test(e.message),
    );

    // Reserve amortized + exact + no-op when already large enough
    const vr = { buf: rt._nv_et(k), len: 0 };
    rt[`nv_reserve_${suffix}`](vr, 0, 1, minCap, false, maxElems);
    assert.equal(vr.buf instanceof Ctor, true);
    assert.equal(vr.buf.length, minCap);
    vr.buf[0] = 7;
    const prevBuf = vr.buf;
    rt[`nv_reserve_${suffix}`](vr, 1, minCap - 1, minCap, false, maxElems);
    assert.equal(vr.buf, prevBuf);
    rt[`nv_reserve_${suffix}`](vr, minCap, 3, minCap, true, maxElems);
    assert.equal(vr.buf.length, minCap + 3);
    assert.equal(vr.buf[0], 7);
    assert.throws(
      () => rt[`nv_reserve_${suffix}`](vr, maxElems, 1, minCap, false, maxElems),
      (e) => rt.is_panic(e) && !rt.is_abort(e) && /capacity overflow/.test(e.message),
    );
  }

  // 2. Dense packed zeroed array helpers (both non-packed `_nv_ea` on 0 and packed `_p` fresh `[]`)
  const za0 = rt.nv_zeroed_arr(0, 8, 100, 42);
  assert.equal(za0.buf, rt._nv_ea(8));
  const za = rt.nv_zeroed_arr(4, 8, 100, 42);
  assert.deepEqual(za, { buf: [42, 42, 42, 42], len: 4 });
  for (let i = 0; i < 4; i++) assert.equal(i in za.buf, true);

  const zap0 = rt.nv_zeroed_arr_p(0, 100, 42);
  assert.equal(Object.isFrozen(zap0.buf), false);
  zap0.buf.push(99);
  assert.deepEqual(zap0.buf, [99]);
  const zap = rt.nv_zeroed_arr_p(3, 100, 7);
  assert.deepEqual(zap, { buf: [7, 7, 7], len: 3 });

  const zafp = rt.nv_zeroed_arr_fn_p(2, 100, () => ({ v: 1 }));
  assert.equal(zafp.len, 2);
  assert.notEqual(zafp.buf[0], zafp.buf[1]);
  const zafp0 = rt.nv_zeroed_arr_fn_p(0, 100, () => ({ v: 1 }));
  assert.equal(Object.isFrozen(zafp0.buf), false);

  const zaftp = rt.nv_zeroed_arr_fn_tracked_p(2, 100, () => ({ v: 2 }));
  assert.equal(rt._boxes.get(zaftp.buf[0]).$b, zaftp.buf);
  assert.equal(rt._boxes.get(zaftp.buf[1]).$o, 1);

  // 3. copy & copy_nonoverlapping across <= 32 loop and > 32 subarray thresholds
  for (const n of [1, 8, 20, 32, 33, 64]) {
    const src = new Uint8Array(n + 4);
    for (let i = 0; i < src.length; i++) src[i] = (i * 13 + 5) & 255;
    const d1 = new Uint8Array(n + 4);
    const d2 = new Uint8Array(n + 4);
    rt.copy_nonoverlapping({ $b: d1, $o: 2 }, { $b: src, $o: 1 }, n);
    rt.copy({ $b: d2, $o: 2 }, { $b: src, $o: 1 }, n);
    assert.deepEqual(Array.from(d1.subarray(2, 2 + n)), Array.from(src.subarray(1, 1 + n)));
    assert.deepEqual(Array.from(d2.subarray(2, 2 + n)), Array.from(src.subarray(1, 1 + n)));
  }

  // 4. minimal-shim tree-shaking isolates each monomorphic TypedArray helper cleanly
  const growU8Only = minimalShim(["__rt.nv_grow_u8(v, 8, 2147483647);"], shimSrc, { module: true });
  assert.deepEqual(growU8Only.names.includes("nv_grow_u8"), true);
  assert.deepEqual(growU8Only.names.includes("nv_grow_u32"), false);
  assert.deepEqual(growU8Only.names.includes("nv_grow_f64"), false);
  assert.deepEqual(growU8Only.names.includes("_nv_ctors"), false);
  assert.deepEqual(growU8Only.names.includes("_nv_et"), false);

  const packedZeroOnly = minimalShim(["__rt.nv_zeroed_arr_p(n, 100, 0);"], shimSrc, { module: true });
  assert.deepEqual(packedZeroOnly.names.includes("nv_zeroed_arr_p"), true);
  assert.deepEqual(packedZeroOnly.names.includes("_nv_ea"), false);
  assert.deepEqual(packedZeroOnly.names.includes("_dangling_of"), false);

  const mod = await import(
    `data:text/javascript;base64,${Buffer.from(growU8Only.source).toString("base64")}`
  );
  const mv = { buf: new Uint8Array(0), len: 0 };
  mod.nv_grow_u8(mv, 8, 2147483647);
  assert.equal(mv.buf instanceof Uint8Array, true);
  assert.equal(mv.buf.length, 8);
});

test("branchless _bstr_is_ascii and _bstr_is_ascii_range agree across all boundary lengths and code units", () => {
  const lengths = [0, 1, 2, 3, 4, 23, 24, 25, 64, 127, 128, 129, 256];
  const nonAscii = ["\x80", "\u0100", "\uD800", "\uFFFF"];
  const padL = "\u00e9\uD800";
  const padR = "\uFFFF\x80";

  for (const n of lengths) {
    // Pure ASCII including 0x00 and 0x7f boundaries
    const ascii =
      n === 0
        ? ""
        : n === 1
          ? "\x7f"
          : "\x00" + "a".repeat(n - 2) + "\x7f";
    assert.equal(rt._bstr_is_ascii(ascii), true, `ascii len=${n}`);
    assert.equal(rt._bstr_is_ascii_range(ascii, 0, n), true, `range full ascii len=${n}`);
    assert.equal(
      rt._bstr_is_ascii_range(padL + ascii + padR, padL.length, n),
      true,
      `range padded ascii len=${n}`,
    );

    if (n === 0) continue;
    const positions = new Set([0, n >> 1, n - 1]);
    for (const pos of positions) {
      for (const ch of nonAscii) {
        const s = "a".repeat(pos) + ch + "b".repeat(n - 1 - pos);
        assert.equal(s.length, n);
        assert.equal(
          rt._bstr_is_ascii(s),
          false,
          `non-ascii len=${n} pos=${pos} code=${ch.charCodeAt(0)}`,
        );
        assert.equal(
          rt._bstr_is_ascii_range(s, 0, n),
          false,
          `range full non-ascii len=${n} pos=${pos} code=${ch.charCodeAt(0)}`,
        );
        assert.equal(
          rt._bstr_is_ascii_range(padL + s + padR, padL.length, n),
          false,
          `range padded non-ascii len=${n} pos=${pos} code=${ch.charCodeAt(0)}`,
        );
      }
    }
  }

  // Standalone minimal-shim extraction of `_bstr_is_ascii_range` must keep `_bstr_wide` intact.
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const rangeOnly = minimalShim(["__rt._bstr_is_ascii_range(s, 1, 200);"], shimSrc, { direct: ["_bstr_is_ascii_range"] });
  const ctx = {};
  vm.runInNewContext(rangeOnly.source, ctx);
  assert.equal(ctx.__rt._bstr_is_ascii_range("\x80" + "a".repeat(200) + "\x80", 1, 200), true);
  assert.equal(ctx.__rt._bstr_is_ascii_range("a".repeat(100) + "\u0100" + "a".repeat(100), 1, 200), false);
});

test("slice_sort direct-value sort preserves stability, panic safety, and _boxes tracking", () => {
  // 1. Stability on both small (insertion) and large (>16 merge) indirect slices with non-zero off.
  for (const len of [0, 1, 2, 5, 16, 17, 45]) {
    const pad = { k: -999, id: -1 };
    const items = Array.from({ length: len }, (_, i) => ({ k: (len - i) % 5, id: i }));
    const buf = [pad, ...items, pad];
    rt.slice_sort_ind(buf, 1, len, null, (_, a, b) => a.k < b.k);
    assert.equal(buf[0], pad);
    assert.equal(buf[len + 1], pad);
    for (let i = 1; i < len; i++) {
      const prev = buf[i];
      const cur = buf[i + 1];
      assert.ok(prev.k < cur.k || (prev.k === cur.k && prev.id < cur.id), `unstable at len=${len} i=${i}`);
    }
  }

  // 2. Direct scalar slices (isIndirect = false) with subslice offset and already-sorted fast path.
  const nums = [99, 5, 1, 4, 2, 3, 88];
  rt.slice_sort_val(nums, 1, 5, null, (_, a, b) => a.$b[a.$o] < b.$b[b.$o]);
  assert.deepEqual(nums, [99, 1, 2, 3, 4, 5, 88]);
  // Already-sorted re-run leaves buffer untouched.
  rt.slice_sort_val(nums, 1, 5, null, (_, a, b) => a.$b[a.$o] < b.$b[b.$o]);
  assert.deepEqual(nums, [99, 1, 2, 3, 4, 5, 88]);

  // 3. Exception safety: comparator throwing midway leaves a valid permutation on `len <= 16`
  //    and leaves `buf` untouched on `len > 16`.
  const orig = [
    { k: 3, id: 0 },
    { k: 1, id: 1 },
    { k: 2, id: 2 },
    { k: 0, id: 3 },
  ];
  const snap = orig.slice();
  let calls = 0;
  assert.throws(() => {
    rt.slice_sort_ind(
      orig,
      0,
      orig.length,
      null,
      (_, a, b) => {
        if (++calls === 3) throw new Error("boom");
        return a.k < b.k;
      });
  }, /boom/);
  assert.equal(orig.length, snap.length);
  assert.equal(new Set(orig).size, snap.length);
  for (const el of snap) assert.ok(orig.includes(el));

  const origLarge = Array.from({ length: 20 }, (_, i) => ({ k: 20 - i, id: i }));
  const snapLarge = origLarge.slice();
  let largeCalls = 0;
  assert.throws(() => {
    rt.slice_sort_ind(origLarge, 0, origLarge.length, null, (_, a, b) => {
      if (++largeCalls === 5) throw new Error("boom-large");
      return a.k < b.k;
    });
  }, /boom-large/);
  assert.deepEqual(origLarge, snapLarge);

  // 4. Heap-allocated indirect slice updates `_boxes` after permutation.
  const cloneObj = (o) => ({ k: o.k, id: o.id });
  const raw = rt.alloc(32, 4);
  const typed = rt.unscale(raw, 8, () => ({ k: 0, id: 0 }), cloneObj);
  const objs = [
    { k: 30, id: 0 },
    { k: 10, id: 1 },
    { k: 20, id: 2 },
    { k: 10, id: 3 },
  ];
  for (let i = 0; i < 4; i++) rt._put(typed.$b, i, objs[i], true);
  rt.slice_sort_ind(typed.$b, 0, 4, null, (_, a, b) => a.k < b.k);
  assert.deepEqual(
    typed.$b.slice(0, 4).map((o) => [o.k, o.id]),
    [
      [10, 1],
      [10, 3],
      [20, 2],
      [30, 0],
    ],
  );
  for (let i = 0; i < 4; i++) {
    assert.equal(rt.ptr_eq(typed.$b[i], { $b: typed.$b, $o: i }), true);
  }
  rt.dealloc(raw, 32, 4);
});

test("safe-Rust runtime regressions: slot key hygiene, flattened array views, __proto__ writes, and boxed aggregate addr", () => {
  // 1. User structs with fields matching historical slot metadata names never collide with slot duck-typing.
  const fc1 = { buf: 1, off: 2, len: 3, pr: 4, ps: 5, sc: 6, es: 7, w: 8, ptr: 9, meta: 10 };
  const fc2 = { buf: 1, off: 2, len: 3, pr: 4, ps: 5, sc: 6, es: 7, w: 8, ptr: 9, meta: 10 };
  const a1 = rt.addr(fc1, 1);
  const a2 = rt.addr(fc2, 1);
  assert.notEqual(a1, 0);
  assert.notEqual(a2, 0);
  assert.notEqual(a1, a2);
  assert.equal(rt.addr(rt.box(fc1), 1), a1);
  assert.equal(rt.ptr_eq(fc1, fc1), true);
  assert.equal(rt.ptr_eq(fc1, rt.box(fc1)), true);
  assert.equal(rt.ptr_eq(fc1, fc2), false);
  assert.equal(rt.ptr_cmp(fc1, fc1, 1), 0);
  assert.equal(rt.unref(fc1), rt.box(fc1));
  assert.equal(rt.unref(fc1).$b[0], fc1);

  // 2. Flattened multi-element array view (`unwindow(slot, width)`) supports reads, writes,
  //    subslice offsets, nested 3D arrays, addr/ptr_eq, copyWithin, and fill.
  const mat = [[10, 20], [30, 40], [50, 60]];
  const flat = rt.unwindow({ $b: mat, $o: 0 }, 2);
  assert.equal(flat.$o, 0);
  assert.equal(flat.$b.length, 6);
  assert.deepEqual([flat.$b[0], flat.$b[1], flat.$b[2], flat.$b[3], flat.$b[4], flat.$b[5]], [10, 20, 30, 40, 50, 60]);
  flat.$b[3] = 400;
  assert.equal(mat[1][1], 400);
  const sub = rt.unwindow({ $b: mat, $o: 1 }, 2);
  assert.equal(sub.$b, flat.$b);
  assert.equal(sub.$o, 2);
  assert.equal(sub.$b[sub.$o], 30);
  assert.equal(sub.$b[sub.$o + 1], 400);
  assert.equal(rt.ptr_eq(flat, { $b: mat, $o: 0 }), true);
  assert.equal(rt.ptr_eq(sub, { $b: mat, $o: 1 }), true);
  assert.equal(rt.addr(sub, 4), rt.addr({ $b: mat, $o: 1 }, 8));
  flat.$b.fill(7, 4, 6);
  assert.deepEqual(mat[2], [7, 7]);
  flat.$b.copyWithin(0, 2, 4);
  assert.deepEqual(mat[0], [30, 400]);

  const cube = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]];
  const f2 = rt.unwindow({ $b: cube, $o: 0 }, 2);
  const f3 = rt.unwindow(f2, 2);
  assert.deepEqual(Array.from(f3.$b), [1, 2, 3, 4, 5, 6, 7, 8]);
  f3.$b[7] = 88;
  assert.equal(cube[1][1][1], 88);

  // Single boxed local fast path stays unwrapped (no Proxy).
  const singleArr = [9, 8];
  const singleUnw = rt.unwindow(rt.box(singleArr), 2);
  assert.equal(singleUnw.$b, singleArr);
  assert.equal(singleUnw.$o, 0);

  // 3. `overwrite` and `_put` define own `"__proto__"` data properties without mutating prototype.
  const target = { ["__proto__"]: 1, x: 2 };
  rt.overwrite(target, { ["__proto__"]: 99, x: 100 });
  assert.equal(Object.getPrototypeOf(target), Object.prototype);
  assert.equal(Object.prototype.hasOwnProperty.call(target, "__proto__"), true);
  assert.equal(target.__proto__, 99);
  assert.equal(target.x, 100);
  rt.overwrite(target, { TAG: "None" });
  assert.equal(Object.prototype.hasOwnProperty.call(target, "__proto__"), false);
  assert.equal(Object.getPrototypeOf(target), Object.prototype);
  rt._put(target, "__proto__", 77);
  assert.equal(Object.prototype.hasOwnProperty.call(target, "__proto__"), true);
  assert.equal(target.__proto__, 77);
  assert.equal(Object.getPrototypeOf(target), Object.prototype);

  // 4. Boxed local aggregate and its first-field slot share the same synthetic address.
  const held = { head: 11 };
  assert.equal(rt.addr(rt.box(held), 1), rt.addr({ $b: held, $o: "head" }, 1));
});

test("Track 1A: lazy _element_view_of, TypedArray subarray / Array Proxy _element_view, chunk_slice, and read_array", () => {
  // 1. Fresh shim keeps _views and _element_view_of null until a sub-range view is materialized.
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = { console };
  vm.runInNewContext(shimSrc, ctx);
  const frt = ctx.__rt;
  assert.equal(frt._views, null);
  assert.equal(frt._element_view_of, null);

  // Whole-buffer _element_view returns buf directly without allocating WeakMaps.
  const wholeU8 = new Uint8Array([1, 2, 3, 4]);
  assert.equal(frt._element_view(wholeU8, 0, 4, 1), wholeU8);
  assert.equal(frt._views, null);
  assert.equal(frt._element_view_of, null);

  // TypedArray chunk_slice lazily initializes _element_view_of so chunk addr/ptr_eq/offset_from work.
  const cBuf = new Uint8Array(40);
  for (let i = 0; i < 40; i++) cBuf[i] = i + 10;
  const cs = frt.chunk_slice({ $b: cBuf, $o: 4, $l: 32 }, 2, 16);
  assert.equal(frt._element_view_of, null);
  const c0 = cs.$b[0];
  const c1 = cs.$b[1];
  assert.notEqual(frt._element_view_of, null);
  assert.equal(c0 instanceof Uint8Array, true);
  assert.equal(types.isProxy(c0), false);
  assert.equal(c0.buffer, cBuf.buffer);
  assert.equal(c0.length, 16);
  assert.equal(c0[0], 14);
  assert.equal(frt.ptr_eq(c0, { $b: cBuf, $o: 4 }), true);
  assert.equal(frt.addr(c0, 16), frt.addr({ $b: cBuf, $o: 4 }, 1));
  assert.equal(frt.offset_from({ $b: c1, $o: 0 }, { $b: c0, $o: 0 }), 16);
  c0[3] = 250;
  assert.equal(cBuf[7], 250);

  // 2. _element_view on Uint8Array uses zero-copy subarray with full identity, aliasing, and overwrite.
  const u8 = new Uint8Array(32);
  for (let i = 0; i < 32; i++) u8[i] = i;
  const u8v = rt._element_view(u8, 6, 16, 1);
  assert.equal(u8v instanceof Uint8Array, true);
  assert.equal(types.isProxy(u8v), false);
  assert.equal(u8v.buffer, u8.buffer);
  assert.equal(u8v.byteOffset, u8.byteOffset + 6);
  assert.equal(u8v.length, 16);
  assert.equal(rt._element_view(u8, 6, 16, 1), u8v);
  assert.equal(rt.ptr_eq(u8v, { $b: u8, $o: 6 }), true);
  assert.equal(rt.addr(u8v, 16), rt.addr({ $b: u8, $o: 6 }, 1));
  const u8v2 = rt._element_view(u8, 10, 8, 1);
  assert.equal(rt.offset_from({ $b: u8v2, $o: 0 }, { $b: u8v, $o: 0 }), 4);
  // Nested _element_view flattens cleanly onto the root TypedArray.
  const nestedU8v = rt._element_view(u8v, 4, 8, 1);
  assert.equal(nestedU8v, u8v2);
  // Two-way mutation and overwrite.
  u8v[2] = 99;
  assert.equal(u8[8], 99);
  u8[9] = 77;
  assert.equal(u8v[3], 77);
  const repl16 = new Uint8Array(16).fill(0x55);
  rt.overwrite(u8v, repl16);
  assert.deepEqual(Array.from(u8.subarray(6, 22)), Array.from(repl16));
  assert.equal(u8[5], 5);
  assert.equal(u8[22], 22);

  // 3. _element_view on plain Array (n=20 Proxy fast path + n=2 small path).
  const arr = Array.from({ length: 30 }, (_, i) => i + 100);
  const av = rt._element_view(arr, 4, 20);
  assert.equal(rt._element_view(arr, 4, 20), av);
  assert.equal(Array.isArray(av), true);
  assert.equal(av.length, 20);
  assert.equal(0 in av, true);
  assert.equal(19 in av, true);
  assert.equal(20 in av, false);
  assert.equal("00" in av, false);
  assert.deepEqual(av.slice(), arr.slice(4, 24));
  assert.deepEqual([...av], arr.slice(4, 24));
  assert.deepEqual(Object.keys(av), Array.from({ length: 20 }, (_, i) => String(i)));
  assert.equal(JSON.stringify(av), JSON.stringify(arr.slice(4, 24)));
  const forOf = [];
  for (const x of av) forOf.push(x);
  assert.deepEqual(forOf, arr.slice(4, 24));
  // Mutating aliasing + overwrite + read_array/write_array + addr/ptr_eq/offset_from.
  av[5] = 999;
  assert.equal(arr[9], 999);
  arr[10] = 888;
  assert.equal(av[6], 888);
  assert.equal(rt.ptr_eq(av, { $b: arr, $o: 4 }), true);
  assert.equal(rt.addr(av, 20), rt.addr({ $b: arr, $o: 4 }, 1));
  const avTail = rt._element_view(arr, 14, 10);
  assert.equal(rt.offset_from({ $b: avTail, $o: 0 }, { $b: av, $o: 0 }), 10);
  const repl20 = Array.from({ length: 20 }, (_, i) => 500 + i);
  rt.overwrite(av, repl20);
  assert.deepEqual(arr.slice(4, 24), repl20);
  assert.equal(arr[3], 103);
  assert.equal(arr[24], 124);
  assert.deepEqual(rt.read_array({ $b: [av], $o: 0 }, 20), repl20);
  assert.deepEqual(rt.read_array({ $b: av, $o: 2, $w: 4 }, 4), [502, 503, 504, 505]);
  rt.write_array({ $b: [av], $o: 0 }, Array.from({ length: 20 }, (_, i) => 700 + i));
  assert.equal(arr[4], 700);
  assert.equal(arr[23], 719);

  // Small plain Array element view (n < 4).
  const av2 = rt._element_view(arr, 1, 2);
  assert.equal(Array.isArray(av2), true);
  assert.deepEqual([...av2], [arr[1], arr[2]]);
  av2[1] = 4321;
  assert.equal(arr[2], 4321);

  // 4. read_array across n = 0, 1, 2, 3, 4, 8, 16, 20 on Uint8Array and plain Array.
  for (const n of [0, 1, 2, 3, 4, 8, 16, 20]) {
    const rU8 = rt.read_array({ $b: u8, $o: 3, $w: n }, n);
    assert.deepEqual(Array.from(rU8), Array.from(u8.subarray(3, 3 + n)));
    const rArr = rt.read_array({ $b: arr, $o: 3, $w: n }, n);
    assert.deepEqual(rArr, arr.slice(3, 3 + n));
  }

  // 5. overwrite deletes own Object.prototype-shadowing keys (`toString`, `__proto__`) and handles self-assign.
  const owObj = { ["__proto__"]: 1, toString: 2, keep: 3 };
  assert.equal(rt.overwrite(owObj, owObj), owObj);
  rt.overwrite(owObj, { keep: 4 });
  assert.equal(Object.prototype.hasOwnProperty.call(owObj, "__proto__"), false);
  assert.equal(Object.prototype.hasOwnProperty.call(owObj, "toString"), false);
  assert.equal(owObj.keep, 4);
});

test("Track 1A: pod_elem_view single-field UnsafeCell<usize> and UnsafeCell<*mut T> fast path", () => {
  const dagUsize = [0, ["s", [], [0, "_0", 0, 1]]];
  const dagPtr = [5, ["s", [], [0, "_0", 0, 1]]];
  const dagAtomicUsize = [0, ["s", [], [0, "_0", 0, 1]], ["s", [], [0, "v", 1, 1]]];
  const dagOther = [0, ["s", [], [0, "val", 0, 1]]];

  const runChecks = (r, isFresh) => {
    // 1. AtomicUsize { v: UnsafeCell { _0: 1 } }
    const cellU = { _0: 1 };
    const atomicU = { v: cellU };
    const pU = { $b: atomicU, $o: "v", $f: 1 };
    const vU = r.pod_elem_view(pU, 1, dagUsize);
    assert.equal(types.isProxy(vU.$b), false);
    if (isFresh) assert.equal(r._pod_elem_view_of, null);
    assert.equal(vU.$b[vU.$o], 1);
    vU.$b[vU.$o] = 42;
    assert.equal(cellU._0, 42);
    cellU._0 = 77;
    assert.equal(vU.$b[vU.$o], 77);
    assert.equal(r.ptr_is_null(vU, 4), false);
    assert.equal(r.addr(vU, 4), r.addr(pU, 4));
    assert.equal(r.addr(vU, 4), r.addr(cellU, 4));
    assert.equal(r.ptr_eq(vU, pU), true);
    assert.equal(r.ptr_eq(pU, vU), true);
    assert.equal(r.ptr_eq(vU, cellU), true);
    assert.equal(r.ptr_eq(cellU, vU), true);
    assert.equal(r.ptr_eq(vU, r.pod_elem_view(pU, 1, dagUsize)), true);
    assert.equal(r.offset_from(vU, vU), 0);
    assert.equal(r.offset_from(vU, pU), 0);
    // Roundtrips via both pod_unproject_or and pod_unelem_view return original pU.
    assert.equal(
      r.pod_unproject_or(vU, "_0", (q) => r.pod_unelem_view(q, 1, dagUsize)),
      pU,
    );
    assert.equal(r.pod_unelem_view(vU, 1, dagUsize), pU);

    // 2. AtomicPtr<u8> { v: UnsafeCell { _0: { $b: targetBuf, $o: 2 } } }
    //    Must NOT dereference the stored pointer slot in addr() or ptr_eq().
    const targetBuf = new Uint8Array([10, 20, 30, 40]);
    const targetSlot = { $b: targetBuf, $o: 2 };
    const cellP = { _0: targetSlot };
    const atomicP = { v: cellP };
    const pP = { $b: atomicP, $o: "v", $f: 1 };
    const vP = r.pod_elem_view(pP, 1, dagPtr);
    assert.equal(types.isProxy(vP.$b), false);
    assert.equal(vP.$b[vP.$o], targetSlot);
    const nextSlot = { $b: targetBuf, $o: 3 };
    vP.$b[vP.$o] = nextSlot;
    assert.equal(cellP._0, nextSlot);
    assert.equal(r.addr(vP, 4), r.addr(pP, 4));
    assert.equal(r.addr(vP, 4), r.addr(cellP, 4));
    assert.notEqual(r.addr(vP, 4), r.addr(nextSlot, 1));
    assert.equal(r.ptr_eq(vP, pP), true);
    assert.equal(r.ptr_eq(vP, cellP), true);
    assert.equal(r.ptr_eq(vP, nextSlot), false);
    assert.equal(r.ptr_eq(vP, targetBuf), false);
    assert.equal(r.pod_unelem_view(vP, 1, dagPtr), pP);

    // 3. 2-level single-field struct chain: Shared { cnt: AtomicUsize { v: UnsafeCell { _0: 5 } } }
    const shared = { cnt: { v: { _0: 5 } } };
    const pSharedCnt = { $b: shared, $o: "cnt", $f: 1 };
    const vCnt = r.pod_elem_view(pSharedCnt, 1, dagAtomicUsize);
    assert.equal(types.isProxy(vCnt.$b), false);
    assert.equal(vCnt.$b[vCnt.$o], 5);
    vCnt.$b[vCnt.$o] = 19;
    assert.equal(shared.cnt.v._0, 19);
    assert.equal(r.addr(vCnt, 4), r.addr(pSharedCnt, 4));
    assert.equal(r.ptr_eq(vCnt, pSharedCnt), true);
    assert.equal(r.pod_unelem_view(vCnt, 1, dagAtomicUsize), pSharedCnt);

    // 4. Transmute from *const usize (fast path) to a differently-named wrapper via pod_unelem_view.
    const transmuted = r.pod_unelem_view(vU, 1, dagOther);
    assert.equal(transmuted.$b[transmuted.$o].val, 77);
    transmuted.$b[transmuted.$o].val = 123;
    assert.equal(cellU._0, 123);

    // 5. Uninitialized field falls back cleanly to slow path and lazily initializes on write.
    const uninit = { v: undefined };
    const pUninit = { $b: uninit, $o: "v", $f: 1 };
    const vUninit = r.pod_elem_view(pUninit, 1, dagUsize);
    vUninit.$b[vUninit.$o] = 55;
    assert.equal(uninit.v._0, 55);
    assert.deepEqual(Object.keys(uninit.v), ["_0"]);
  };

  // Run against fresh shim (_bv === null initially) and full global shim (_bv !== null).
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const freshCtx = { console };
  vm.runInNewContext(shimSrc, freshCtx);
  runChecks(freshCtx.__rt, true);
  runChecks(rt, false);

  // Verify scale_scalar on fast-path pod_elem_view aliases bytes and preserves addr/ptr_eq.
  const cellB = { _0: 0x11223344 };
  const atomicB = { v: cellB };
  const pB = { $b: atomicB, $o: "v", $f: 1 };
  const vB = rt.pod_elem_view(pB, 1, dagUsize);
  const bytesB = rt.scale_scalar(vB, 4, "u32");
  assert.deepEqual([bytesB.$b[0], bytesB.$b[1], bytesB.$b[2], bytesB.$b[3]], [0x44, 0x33, 0x22, 0x11]);
  bytesB.$b[0] = 0x99;
  assert.equal(cellB._0, 0x11223399);
  assert.equal(rt.addr(bytesB, 1), rt.addr(pB, 4));
  assert.equal(rt.addr({ $b: bytesB.$b, $o: 2 }, 1), rt.addr(pB, 4) + 2);
  assert.equal(rt.ptr_eq(bytesB, pB), true);
  assert.equal(rt.ptr_eq(bytesB, vB), true);
});

test("Track 1E: Symbol-backed _blocks/_blk_get, _put fast path, bstr_bytes short/empty cache, scalar fast path, and _addr_resolve fast path", async () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");

  // 1. Symbol-backed _blocks / _blk_get / _blk API compatibility + lifecycle + minimalShim elision
  {
    const ctx = { console, TextEncoder, TextDecoder, Uint8Array };
    vm.runInNewContext(shimSrc, ctx);
    const r = ctx.__rt;
    assert.equal(typeof r._blk, "symbol");
    assert.equal(r._blk_get(null), undefined);
    assert.equal(r._blk_get(undefined), undefined);
    assert.equal(r._blocks.get(null), undefined);
    assert.equal(r._blocks.has(null), false);
    assert.equal(r._blocks.delete(null), false);

    const a = r.alloc(16, 4);
    const b = r.alloc_zeroed(64, 4);
    assert.equal(r._blocks.has(a.$b), true);
    assert.equal(r._blocks.get(a.$b), a.$b[r._blk]);
    assert.equal(r._blk_get(a.$b), a.$b[r._blk]);
    // Packed backing array: only numeric indices 0..15, zero non-index enumerable keys.
    assert.deepEqual(
      Object.keys(a.$b).filter((k) => !/^\d+$/.test(k)),
      [],
    );
    assert.equal(Object.keys(a.$b).length, 16);

    const ua = r.unscale(a, 4);
    const ub = r.unscale_scalar(b, 4, () => 0, "u32");
    assert.equal(r._blk_get(ua.$b).es, 4);
    assert.equal(r._blk_get(ub.$b).es, 4);
    assert.equal(r._blk_get(ub.$b).bytes, 64);

    const rb = r.realloc(ub, 64, 4, 128);
    assert.equal(r._blk_get(ub.$b), undefined);
    assert.equal(r._blocks.has(ub.$b), false);
    assert.equal(r._blk_get(rb.$b).bytes, 128);

    r.dealloc(ua, 16, 4);
    assert.equal(r._blocks.has(ua.$b), false);
    assert.equal(r._blk_get(ua.$b), undefined);
    assert.throws(() => r._heap_block(ua.$b), /has been freed/);

    const manual = [];
    assert.equal(r._blocks.set(manual, { bytes: 8, es: 1 }), r._blocks);
    assert.equal(r._blocks.has(manual), true);
    assert.equal(r._blk_get(manual).bytes, 8);
    assert.equal(r._blocks.delete(manual), true);
    assert.equal(r._blocks.delete(manual), false);
    assert.equal(r._blk_get(manual), undefined);

    // mires-runtime elides _blocks/_blk_get when _register is absent
    const noReg = minimalShim([], shimSrc, { module: true, direct: ["_put", "addr"] });
    assert.match(noReg.source, /const \$rt__blocks = null;/);
    assert.match(noReg.source, /function \$rt__blk_get\(\) \{ return undefined; \}/);
  }

  // 2. _put and _put_tracked primitive fast path, _pod_view_of, object overwrite, _boxes tracking, and __proto__
  {
    const ctx = { console, Uint8Array };
    vm.runInNewContext(shimSrc, ctx);
    const r = ctx.__rt;
    const u8 = new Uint8Array(8);
    for (let i = 0; i < 8; i++) r._put(u8, i, i * 11);
    assert.deepEqual([...u8], [0, 11, 22, 33, 44, 55, 66, 77]);

    const arr = [undefined, undefined, undefined, undefined];
    r._put(arr, 0, true);
    r._put(arr, 1, "hi");
    r._put(arr, 2, null);
    r._put(arr, 3, BigInt(99));
    assert.deepEqual(arr, [true, "hi", null, BigInt(99)]);

    // Heap aggregate tracking even when old === value (pre-populated without _boxes)
    const heap = r.unscale(r.alloc(16, 4), 4);
    const agg = { v: 1 };
    heap.$b[0] = agg;
    assert.equal(r._boxes.has(agg), false);
    r._put(heap.$b, 0, agg);
    assert.equal(r._boxes.has(agg), true);
    r._put(heap.$b, 0, { v: 42 });
    assert.equal(heap.$b[0], agg);
    assert.equal(agg.v, 42);

    // _put_tracked primitive fast path + tracked object store
    const tbuf = [undefined, undefined];
    r._put_tracked(tbuf, 0, 123);
    assert.equal(tbuf[0], 123);
    const trackedObj = { k: 7 };
    r._put_tracked(tbuf, 1, trackedObj);
    assert.equal(r._boxes.get(trackedObj).$b, tbuf);
    r._put_tracked(tbuf, 1, { k: 8 });
    assert.equal(tbuf[1], trackedObj);
    assert.equal(trackedObj.k, 8);

    // _pod_view_of Proxy compatibility for both primitives and objects
    const backing = [10, 20];
    const pv = r.pod_view({ $b: backing, $o: 0 }, (x) => x + 1, (x) => x - 1);
    r._put(pv.$b, 1, 51);
    assert.equal(backing[1], 50);

    // __proto__ safe defineProperty path preserved
    const obj = {};
    r._put(obj, "__proto__", { p: 1 });
    assert.deepEqual(Object.getOwnPropertyDescriptor(obj, "__proto__").value, { p: 1 });
  }

  // 3. bstr_bytes empty-string singleton, short-string _bshort_* cache, short subslice propagation, and detach_str_memo
  {
    const jobs = [];
    const ctx = {
      console,
      Uint8Array,
      queueMicrotask: (fn) => jobs.push(fn),
    };
    vm.runInNewContext(shimSrc, ctx);
    const r = ctx.__rt;

    // Empty string returns shared singleton
    const e1 = r.bstr_bytes("");
    const e2 = r.bstr_bytes("");
    assert.equal(e1, e2);
    assert.equal(e1.$l, 0);
    assert.equal(e1.$o, 0);
    assert.equal(e1.$b.length, 0);

    // Short string caches in _bshort_* ring and arms microtask reset
    const s1 = r.bstr_bytes("short-token");
    const s2 = r.bstr_bytes("short-token");
    assert.equal(s1, s2);
    assert.equal(s1.$l, 11);
    assert.equal(jobs.length, 1);

    // detach_str_memo protects cached short string AND evicted short string aliases
    const aliasA = r.bstr_bytes("detach-me");
    const aliasB = r.bstr_bytes("detach-me");
    assert.equal(aliasA, aliasB);
    const detWhileCached = r.detach_str_memo(aliasA);
    assert.notEqual(detWhileCached.$b, aliasA.$b);
    detWhileCached.$b[0] = 0x58;
    assert.equal(r.bstr_bytes("detach-me").$b[0], 0x64); // 'd'
    // Evict "detach-me" from 4-slot short ring, then detach aliasB: must STILL copy
    r.bstr_bytes("evict-1");
    r.bstr_bytes("evict-2");
    r.bstr_bytes("evict-3");
    r.bstr_bytes("evict-4");
    const detAfterEvict = r.detach_str_memo(aliasB);
    assert.notEqual(detAfterEvict.$b, aliasB.$b);
    detAfterEvict.$b[0] = 0x59;
    assert.equal(aliasA.$b[0], 0x64);

    // Short subslices propagated from long memoized string share parent buffer WITHOUT evicting long _bsub_*
    let doc = "";
    for (let i = 0; i < 320; i++) doc += String.fromCharCode(33 + ((i * 7 + (i >> 3)) % 90));
    const docView = r.bstr_bytes(doc);
    const longTail = r.bstr_get_from(doc, 32); // 288 bytes -> _bsub_*
    const subA = r.bstr_get(longTail, 4, 24); // 20 bytes -> _bshort_*
    const subB = r.bstr_get_to(subA, 8); // 8 bytes -> _bshort_* (propagated from short parent!)
    assert.equal(r.bstr_bytes(subA).$b, docView.$b);
    assert.equal(r.bstr_bytes(subA).$o, 36);
    assert.equal(r.bstr_bytes(subB).$b, docView.$b);
    assert.equal(r.bstr_bytes(subB).$o, 36);
    assert.equal(r.bstr_bytes(subB).$l, 8);
    // 5 more short subslices churn _bshort_* without evicting longTail from _bsub_*!
    const subC = r.bstr_get(longTail, 10, 30);
    const subD = r.bstr_get(longTail, 20, 40);
    const subE = r.bstr_get(longTail, 30, 50);
    const subF = r.bstr_get(longTail, 40, 60);
    const subG = r.bstr_get(longTail, 50, 70);
    assert.equal(r.bstr_bytes(subG).$b, docView.$b);
    assert.equal(r.bstr_bytes(subG).$o, 82);
    assert.equal(r.bstr_bytes(longTail).$b, docView.$b);
    assert.equal(r.bstr_bytes(longTail).$o, 32);
    assert.equal(subC.length + subD.length + subE.length + subF.length, 80);

    // Flushing microtask resets both _bsub_* and _bshort_*
    while (jobs.length > 0) jobs.shift()();
    const afterReset = r.bstr_bytes("short-token");
    assert.notEqual(afterReset, s1);
  }

  // 4. _scalar_parts static table, _scalar_load/_scalar_store bitwise fast paths, and _parse_idx Proxy traps
  {
    const ctx = { console, Uint8Array, Int8Array, Uint16Array, Int16Array, Uint32Array, Int32Array, Float32Array, Float64Array, DataView, ArrayBuffer };
    vm.runInNewContext(shimSrc, ctx);
    const r = ctx.__rt;

    // Invalid kinds including Object.prototype keys must return null
    for (const bad of ["toString", "constructor", "__proto__", "valueOf", "u8", "i8", "f16", "f128", "", null, 32]) {
      assert.equal(r._scalar_parts(bad), null, `expected null for ${String(bad)}`);
    }
    // Valid kinds return stable static descriptors
    assert.equal(r._scalar_parts("u32"), r._scalar_parts("u32"));
    assert.deepEqual({ ...r._scalar_parts("i16") }, { kind: "i", bits: 16, size: 2 });
    assert.deepEqual({ ...r._scalar_parts("f64") }, { kind: "f", bits: 64, size: 8 });
    assert.deepEqual({ ...r._scalar_parts("i128") }, { kind: "i", bits: 128, size: 16 });

    // Roundtrip _scalar_load / _scalar_store across 16/32/64/128-bit int & float boundary values
    const buf = new Array(32).fill(0);
    const cases = [
      ["u16", 0, 0xbeef],
      ["i16", 2, -32768],
      ["i16", 4, -1],
      ["u32", 6, 0xdeadbeef],
      ["i32", 10, -2147483648],
      ["i32", 14, -123456789],
      ["f32", 18, 3.25],
      ["f64", 0, -12345.625],
      ["u64", 8, (BigInt(0xfedcba98) << BigInt(32)) | BigInt(0x76543210)],
      ["i64", 16, -(BigInt(1) << BigInt(62)) - BigInt(17)],
      ["u128", 0, (BigInt(0x12345678) << BigInt(96)) | BigInt(0x9abcdef0)],
      ["i128", 16, -(BigInt(1) << BigInt(120)) - BigInt(5)],
    ];
    for (const [kind, off, val] of cases) {
      const parts = r._scalar_parts(kind);
      r._scalar_store(buf, off, parts, val);
      assert.equal(r._scalar_load(buf, off, parts), val, `roundtrip failed for ${kind}`);
    }

    // scale_scalar Proxy traps via _parse_idx: valid indices, non-canonical keys, and shifts
    const words = [0x11223344, 0x55667788];
    const bv = r.scale_scalar({ $b: words, $o: 0 }, 4, "u32");
    assert.equal(bv.$b.length, 8);
    assert.deepEqual(
      [bv.$b[0], bv.$b[1], bv.$b[2], bv.$b[3], bv.$b[4], bv.$b[5], bv.$b[6], bv.$b[7]],
      [0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55],
    );
    assert.equal("0" in bv.$b, true);
    assert.equal("7" in bv.$b, true);
    assert.equal("8" in bv.$b, false);
    assert.equal("00" in bv.$b, false);
    assert.equal("-1" in bv.$b, false);
    assert.equal(bv.$b["00"], undefined);
    bv.$b[5] = 0xaa;
    assert.equal(words[1], 0x5566aa88);
    // Repeated scale_scalar call hits cache with zero-alloc key
    assert.equal(r.scale_scalar({ $b: words, $o: 0 }, 4, "u32").$b, bv.$b);
    const sbv = r.scale_scalar({ $b: words, $o: 0 }, 4, "u32", true);
    assert.notEqual(sbv.$b, bv.$b);
    assert.equal(sbv.$b[5], -86); // 0xaa as i8
  }

  // 5. _addr_resolve fast path (_bv === null) matches slow path across all pointer flavors
  {
    const ext = minimalShim([], shimSrc, {
      module: true,
      direct: ["alloc", "dealloc", "unscale", "box", "_dangling", "addr", "ptr_align_mask"],
    });
    const mrt = await import(`data:text/javascript;base64,${Buffer.from(ext.source).toString("base64")}`);
    assert.equal(mrt._bv, null);
    const arr = [1, 2, 3, 4, 5, 6, 7, 8];
    const heap = mrt.unscale(mrt.alloc(32, 4), 4);
    const boxedObj = { a: 1 };
    const boxedSlot = mrt.box(boxedObj);
    const dang = mrt._dangling(8);
    for (const [p, size] of [
      [{ $b: arr, $o: 0 }, 1],
      [{ $b: arr, $o: 5 }, 1],
      [{ $b: arr, $o: 3 }, 4],
      [{ $b: arr, $o: 7, $s: 4 }, 4],
      [{ $b: arr, $o: 2, $es: 4 }, 1],
      [{ $b: arr, $o: 3, $w: 2 }, 4],
      [heap, 4],
      [{ $b: heap.$b, $o: 2 }, 4],
      [boxedSlot, 8],
      [dang, 8],
      [{ $b: dang.$b, $o: 3 }, 1],
    ]) {
      const a = mrt.addr(p, size) >>> 0;
      for (const mask of [1, 3, 7, 15]) {
        assert.equal(mrt.ptr_align_mask(p, size, mask), a & mask);
      }
    }
    assert.equal(mrt.addr(boxedSlot, 8), mrt.addr(boxedObj, 8));
    mrt.dealloc(heap, 32, 4);
  }
});

test("lazy _flatten_views and _flatten_view_of preserve fast paths until _flatten_view is used", () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = { console };
  vm.runInNewContext(shimSrc, ctx);
  const frt = ctx.__rt;

  // Fresh shim keeps _flatten_views and _flatten_view_of null so copy/compare/addr stay fast.
  assert.equal(frt._flatten_views, null);
  assert.equal(frt._flatten_view_of, null);

  // Ordinary bare/window/boxed/field unwindow and copy_nonoverlapping / compare_bytes keep them null.
  const bare = [10, 20, 30];
  assert.equal(frt.unwindow(bare, 3).$b, bare);
  assert.equal(frt.unwindow({ $b: bare, $o: 0, $w: 3 }, 3).$b, bare);
  assert.equal(frt.unwindow(frt.box(bare), 3).$b, bare);
  assert.equal(frt.unwindow({ $b: { xs: bare }, $o: "xs" }, 3).$b, bare);
  const a = new Uint8Array([1, 2, 3, 4]);
  const b = new Uint8Array(4);
  frt.copy_nonoverlapping({ $b: b, $o: 0 }, { $b: a, $o: 0 }, 4);
  assert.equal(frt.compare_bytes({ $b: a, $o: 0 }, { $b: b, $o: 0 }, 4), 0);
  assert.equal(frt._flatten_views, null);
  assert.equal(frt._flatten_view_of, null);

  // Multi-row unwindow lazily initializes both WeakMaps and maintains flattened aliasing.
  const rows = [
    [1, 2],
    [3, 4],
    [5, 6],
  ];
  const flat = frt.unwindow({ $b: rows, $o: 1 }, 2);
  assert.notEqual(frt._flatten_views, null);
  assert.notEqual(frt._flatten_view_of, null);
  assert.equal(flat.$o, 2);
  assert.equal(flat.$b[0], 1);
  assert.equal(flat.$b[2], 3);
  assert.equal(flat.$b[5], 6);
  flat.$b[3] = 44;
  assert.equal(rows[1][1], 44);
  assert.deepEqual(Array.from(flat.$b.slice(1, 5)), [2, 3, 44, 5]);
  // Memoization returns identical view object and resolves addr/ptr_eq through _flatten_view_of.
  const flat2 = frt.unwindow({ $b: rows, $o: 0 }, 2);
  assert.equal(flat2.$b, flat.$b);
  assert.equal(frt.ptr_eq({ $b: flat.$b, $o: 2 }, { $b: rows, $o: 1 }), true);
});

test("v6 Track 1A: _view_sym per-view tagging keeps plain fast paths live alongside active exotic views", () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = {
    console, Buffer, Uint8Array, Int8Array, Uint16Array, Int16Array,
    Uint32Array, Int32Array, Float32Array, Float64Array, BigInt64Array, BigUint64Array,
    DataView, ArrayBuffer, TextEncoder, TextDecoder,
  };
  vm.runInNewContext(shimSrc, ctx);
  const rt = ctx.__rt;

  // Activate _bv and materialize every exotic view kind in the same realm.
  rt._bv_enable;
  const u8 = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const u32 = new Uint32Array([0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00]);
  const arr = [10, 20, 30, 40, 50, 60];
  const rows = [[1, 2], [3, 4], [5, 6]];
  const obj = { a: 42, b: 99 };
  const dagPod = [4, ["s", [], [0, "a", 0, 4]]];
  const dagElem = [1, ["s", [], [0, "a", 0, 1]]];
  const podArr = [{ a: 1 }, { a: 2 }];

  const evTyped = rt._element_view(u8, 1, 4, 1);
  const evArrSmall = rt._element_view(arr, 1, 2, 4);
  const evArrProxy = rt._element_view(arr, 1, 4, 4);
  const evPlain = rt._element_view(u8, 0, u8.length, 1);
  const chunkTyped = rt.chunk_slice({ $b: u8, $o: 0, $w: 2 }, 4, 2).$b;
  const chunkTypedSub = chunkTyped[0];
  const chunkArr = rt.chunk_slice({ $b: arr, $o: 0, $w: 2 }, 3, 2).$b;
  const flatView = rt._flatten_view(rows, 2);
  const fieldView = rt._field_view(obj, "a");
  const bvTyped = rt._byte_view(u32, 4, "u32", false);
  const bvProxy = rt._byte_view([1, 2], 4, "u32", false);
  const signTyped = rt.byte_sign({ $b: u8, $o: 0 }, true).$b;
  const signArr = rt.byte_sign({ $b: arr, $o: 0 }, true).$b;
  const scalarTyped = rt._scalar_view({ $b: u8, $o: 0 }, 4, "u32").$b;
  const scalarDv = rt._scalar_view({ $b: u8, $o: 1 }, 4, "u32").$b;
  const scalarArr = rt._scalar_view({ $b: arr, $o: 0 }, 2, "u16").$b;
  const podView = rt.pod_view({ $b: [1, 2], $o: 0 }, (x) => x, (x) => x).$b;
  const podStride = rt.pod_stride_view(
    { $b: [1, 2], $o: 0 }, 4, 4, () => new Uint8Array(4), () => 0, () => new Uint8Array(4), () => 0,
  ).$b;
  const podByte = rt._pod_byte_view(podArr, 4, dagPod, false);
  const podUnbyte = rt.pod_unbyte_view({ $b: u8, $o: 0 }, 4, dagPod).$b;
  const podByteArr = rt.pod_byte_array_view({ $b: podArr, $o: 0 }, 4, dagPod, false).$b;
  const podByteArrEl = podByteArr[0];
  const podElem = rt._pod_elem_view(podArr, 1, dagElem);
  const podUnelem = rt.pod_unelem_view({ $b: arr, $o: 0 }, 1, dagElem).$b;
  const podElemArr = rt.pod_elem_array_view({ $b: podArr, $o: 0 }, 1, dagElem).$b;
  const podElemArrEl = podElemArr[0];
  const prefixNs = rt._bv.prefix_ns({ $b: [obj], $o: 0 }, 4).$b;
  const rawSplit = rt.alloc(32, 1);
  rawSplit.$b[24] = 0x80;
  rt.byte_slice_ref({ $b: rawSplit.$b, $o: 24, $l: 8 }, false);
  const sp = rt._split_init(rawSplit.$b, rt._blk_get(rawSplit.$b), 8, 8, undefined, 0);
  assert.ok(sp !== undefined);

  const nonProxyViews = [evTyped, evArrSmall, chunkTypedSub, fieldView, bvTyped, signTyped, scalarTyped, scalarArr, prefixNs, sp.buf];
  const allViews = [
    ...nonProxyViews,
    evArrProxy, chunkTyped, chunkArr, flatView, bvProxy, signArr, scalarDv,
    podView, podStride, podByte, podUnbyte, podByteArr, podByteArrEl,
    podElem, podUnelem, podElemArr, podElemArrEl,
  ];
  for (const v of allViews) {
    assert.equal(v[rt._view_sym], 1);
  }
  for (const v of nonProxyViews) {
    // Non-enumerable symbol: invisible to Object.assign and Object.keys
    const assigned = Object.assign({}, v);
    assert.equal(assigned[rt._view_sym], undefined);
  }
  // Plain buffers and user structs must NEVER carry _view_sym
  assert.equal(evPlain, u8);
  for (const plain of [u8, u32, arr, rows, obj, rawSplit.$b]) {
    assert.equal(plain[rt._view_sym], undefined);
  }

  // Boxed _element_view must still unwrap accurately in _addr_resolve / addr!
  const boxedEv = rt.box(evArrProxy);
  assert.equal(rt.addr(boxedEv, 4), rt.addr({ $b: arr, $o: 1 }, 4));
  const boxedSub = rt.box(evTyped);
  assert.equal(rt.addr(boxedSub, 1), rt.addr({ $b: u8, $o: 1 }, 1));

  // slice_from_parts & byte_slice_ref work on both plain buffers AND byte views when _bv is active
  const plainSlice = rt.slice_from_parts({ $b: u8, $o: 2 }, 4, 1);
  assert.equal(plainSlice.$b, u8);
  assert.equal(plainSlice.$o, 2);
  assert.equal(plainSlice.$l, 4);
  const signedBvSlice = rt.slice_from_parts({ $b: bvTyped, $o: 0 }, 4, -1);
  assert.ok(signedBvSlice.$b instanceof Int8Array);
  assert.equal(signedBvSlice.$b[0], 0x44);
  const heapByte = rt.alloc(16, 1);
  assert.equal(rt._blk_get(heapByte.$b).fresh, true);
  rt.byte_slice_ref({ $b: heapByte.$b, $o: 0, $l: 16 }, false);
  assert.equal(rt._blk_get(heapByte.$b).fresh, false);
  // Freed byte_slice_ref still aborts for non-zero len and allows zero len
  rt.dealloc(heapByte, 16, 1);
  assert.equal(rt.byte_slice_ref({ $b: heapByte.$b, $o: 0, $l: 0 }, false).$l, 0);
  assert.throws(() => rt.byte_slice_ref({ $b: heapByte.$b, $o: 0, $l: 4 }, false), /has been freed/);

  // copy_nonoverlapping / copy / compare_bytes / write_bytes / bstr_copy_to / bstr_cmp_ptr on byte-heap Arrays & Uint8Array
  const hDst = rt.alloc(16, 1);
  const roSrc = rt.bstr_bytes("Hello, TOML 123!");
  rt.copy_nonoverlapping(hDst, roSrc, 16);
  assert.equal(rt._blk_get(hDst.$b).fresh, false);
  assert.equal(rt.compare_bytes(hDst, roSrc, 16), 0);
  assert.equal(rt.compare_bytes(roSrc, hDst, 16), 0);
  assert.equal(rt.bstr_cmp_ptr("Hello, TOML 123!", 0, hDst, 16), 0);
  assert.ok(rt.bstr_cmp_ptr("Hello, TOML 124!", 0, hDst, 16) > 0);
  const u8Out = new Uint8Array(16);
  rt.copy_nonoverlapping({ $b: u8Out, $o: 0 }, hDst, 16);
  assert.equal(rt.compare_bytes({ $b: u8Out, $o: 0 }, roSrc, 16), 0);

  // bstr_copy_to into fresh byte-heap Array clears fresh flag and writes exact bytes
  const hStr = rt.alloc(12, 1);
  assert.equal(rt._blk_get(hStr.$b).fresh, true);
  rt.bstr_copy_to("serde_yaml!!", 0, hStr, 12);
  assert.equal(rt._blk_get(hStr.$b).fresh, false);
  assert.equal(rt.bstr_cmp_ptr("serde_yaml!!", 0, hStr, 12), 0);

  // write_bytes into byte-heap Array & Uint8Array, while still refusing retyped non-scalar blocks
  rt.write_bytes(hStr, 0x2a, 12);
  assert.deepEqual(Array.from(hStr.$b.slice(0, 12)), new Array(12).fill(0x2a));
  const zBlock = rt.alloc_zeroed(16, 4);
  rt.unscale(zBlock, 4, () => ({ x: 0 }));
  assert.throws(() => rt.write_bytes(zBlock, 1, 4), /non-scalar/);

  // Scaled matching TypedArray fast path in compare_bytes (Uint16Array, Uint32Array, Int32Array, Float64Array, BigInt64Array)
  const a16 = new Uint16Array([100, 200, 300, 400]);
  const b16 = new Uint16Array([100, 200, 301, 400]);
  assert.equal(rt.compare_bytes({ $b: a16, $o: 0, $s: 2 }, { $b: b16, $o: 0, $s: 2 }, 4), 0);
  assert.ok(rt.compare_bytes({ $b: a16, $o: 0, $s: 2 }, { $b: b16, $o: 0, $s: 2 }, 8) < 0);
  assert.ok(rt.compare_bytes({ $b: b16, $o: 4, $s: 2 }, { $b: a16, $o: 4, $s: 2 }, 4) > 0);
  const a32 = new Int32Array([-10, 0, 10]);
  const b32 = new Int32Array([-10, 0, 5]);
  assert.ok(rt.compare_bytes({ $b: a32, $o: 0, $s: 4 }, { $b: b32, $o: 0, $s: 4 }, 12) > 0);
  const a64 = new BigInt64Array([BigInt(-5), BigInt(10)]);
  const b64 = new BigInt64Array([BigInt(-5), BigInt(20)]);
  assert.ok(rt.compare_bytes({ $b: a64, $o: 0, $s: 8 }, { $b: b64, $o: 0, $s: 8 }, 16) < 0);
  // Unaligned byte offset/count still aborts cleanly via slow path
  assert.throws(() => rt.compare_bytes({ $b: a16, $o: 1, $s: 2 }, { $b: b16, $o: 1, $s: 2 }, 2), /compare_bytes/);

  // Exotic views still route to slow path accurately (e.g. copy through byte_view / _element_view / _flatten_view)
  const wSrc = new Uint32Array([0x04030201]);
  const wBv = rt.scale_scalar({ $b: wSrc, $o: 0 }, 4, "u32");
  const dstBytes = new Uint8Array(4);
  rt.copy_nonoverlapping({ $b: dstBytes, $o: 0 }, wBv, 4);
  assert.deepEqual(Array.from(dstBytes), [1, 2, 3, 4]);
  assert.equal(rt.compare_bytes({ $b: dstBytes, $o: 0 }, wBv, 4), 0);

  rt.dealloc(hDst, 16, 1);
  rt.dealloc(hStr, 12, 1);
  rt.dealloc(rawSplit, 32, 1);
});

test("v6 Track 1A: _bstr_is_ascii Buffer.byteLength, bstr_bytes promotion/_bsub_prop reset, bstr_bytes_const, and bstr_sub*", () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const jobs = [];
  const ctxWithBuf = {
    console, Buffer, Uint8Array, queueMicrotask: (fn) => jobs.push(fn),
  };
  vm.runInNewContext(shimSrc, ctxWithBuf);
  const r = ctxWithBuf.__rt;

  const ctxNoBuf = { console, Uint8Array };
  vm.runInNewContext(shimSrc, ctxNoBuf);
  const rNoBuf = ctxNoBuf.__rt;

  // 1. _bstr_is_ascii & _bstr_is_ascii_range agree with & without Buffer on long strings, lone surrogates, astral chars
  const asciiCases = [
    ["a".repeat(129), true],
    ["\x00".repeat(256), true],
    ["\x7f".repeat(256), true],
    ["\x80" + "a".repeat(200), false],
    ["a".repeat(100) + "\x80" + "a".repeat(100), false],
    ["a".repeat(200) + "\x80", false],
    ["a".repeat(200) + "\ud800", false],
    ["\udc00" + "a".repeat(200), false],
    ["a".repeat(100) + "\udc00\ud800" + "a".repeat(100), false],
    ["a".repeat(200) + "😀", false],
    ["a".repeat(200) + "\u07ff", false],
    ["a".repeat(200) + "\uffff", false],
  ];
  for (const [str, expected] of asciiCases) {
    assert.equal(r._bstr_is_ascii(str), expected);
    assert.equal(rNoBuf._bstr_is_ascii(str), expected);
    assert.equal(r._bstr_is_ascii_range(str, 0, str.length), expected);
    assert.equal(rNoBuf._bstr_is_ascii_range(str, 0, str.length), expected);
  }
  const mixedRange = "é" + "a".repeat(200) + "é";
  assert.equal(r._bstr_is_ascii_range(mixedRange, 1, 200), true);
  assert.equal(r._bstr_is_ascii_range(mixedRange, 0, 201), false);
  assert.equal(r._bstr_is_ascii_range(mixedRange, 1, 201), false);

  // 2. bstr_bytes promotion into long ring + _bsub_prop reset on microtask clear
  assert.equal(r._bsub_prop, null);
  let doc = "";
  for (let i = 0; i < 300; i++) doc += String.fromCharCode(48 + (i % 70));
  const docRec = r.bstr_bytes(doc);
  assert.notEqual(r._bsub_prop, null);
  // Evict doc from the 4-slot _bsub_* ring with 4 long subslices, then hit memo.map -> promotes back into ring
  const l1 = r.bstr_sub_from(doc, 10, () => { throw new Error("fail"); });
  const l2 = r.bstr_sub_from(doc, 20, () => { throw new Error("fail"); });
  const l3 = r.bstr_sub_from(doc, 30, () => { throw new Error("fail"); });
  const l4 = r.bstr_sub_from(doc, 40, () => { throw new Error("fail"); });
  assert.equal(r.bstr_bytes(l1).$b, docRec.$b);
  assert.equal(r.bstr_bytes(l4).$b, docRec.$b);
  // Calling bstr_bytes(doc) hits memo.map and promotes doc into _bsub_*
  assert.equal(r.bstr_bytes(doc), docRec);
  assert.equal(l2.length, 280);
  assert.equal(l3.length, 270);
  // Flush microtask: clears rings + memo.map AND resets _bsub_prop back to null!
  while (jobs.length > 0) jobs.shift()();
  assert.equal(r._bsub_prop, null);
  // Short-string-only cache also resets _bsub_prop and ring indices cleanly
  r.bstr_bytes("tok-a");
  assert.notEqual(r._bsub_prop, null);
  while (jobs.length > 0) jobs.shift()();
  assert.equal(r._bsub_prop, null);
  const tokB = r.bstr_bytes("tok-b");
  assert.equal(r.bstr_bytes("tok-b"), tokB);
  const subTok = r.bstr_sub("tok-b", 1, 4, () => { throw new Error("fail"); });
  assert.equal(subTok, "ok-");
  assert.equal(r.bstr_bytes(subTok).$b, tokB.$b);
  assert.equal(r.bstr_bytes(subTok).$o, 1);

  // 3. bstr_sub* fast paths (start === 0, end === len, full range) & fail callback dispatch
  assert.equal(r.bstr_sub_from("hello", 0, () => "bad"), "hello");
  assert.equal(r.bstr_sub_to("hello", 5, () => "bad"), "hello");
  assert.equal(r.bstr_sub("hello", 0, 5, () => "bad"), "hello");
  assert.equal(r.bstr_sub("hello", 1, 4, () => "bad"), "ell");
  assert.equal(r.bstr_sub_from("hello", 2, () => "bad"), "llo");
  assert.equal(r.bstr_sub_to("hello", 3, () => "bad"), "hel");
  // UTF-8 continuation byte boundary failure invokes fail callback with or without loc
  const utf8Hi = r.bstr_in("é!"); // 0xc3 0xa9 0x21
  assert.equal(r.bstr_sub(utf8Hi, 0, 1, () => "err-thunk"), "err-thunk");
  assert.deepEqual(
    r.bstr_sub(utf8Hi, 0, 1, (s, a, b, loc) => [s, a, b, loc], "L1"),
    [utf8Hi, 0, 1, "L1"],
  );
  assert.deepEqual(
    r.bstr_sub_from(utf8Hi, 1, (s, a, b, loc) => [s, a, b, loc], "L2"),
    [utf8Hi, 1, 3, "L2"],
  );
  assert.deepEqual(
    r.bstr_sub_to(utf8Hi, 1, (s, a, b, loc) => [s, a, b, loc], "L3"),
    [utf8Hi, 0, 1, "L3"],
  );

  // 4. bstr_bytes_const caches read-only static views and detaches safely via detach_str_memo
  const c0 = r.bstr_bytes_const("");
  assert.equal(c0.$l, 0);
  const c1 = r.bstr_bytes_const("static-key");
  assert.equal(r.bstr_bytes_const("static-key"), c1);
  const cLong = "k".repeat(120);
  const c2 = r.bstr_bytes_const(cLong);
  assert.equal(r.bstr_bytes_const(cLong), c2);
  assert.equal(c2.$b[0], 107);
  const det = r.detach_str_memo(c1);
  assert.notEqual(det.$b, c1.$b);
  det.$b[0] = 0x58;
  assert.equal(c1.$b[0], 0x73);
});

test("v6 Track 1A: addr_diff matches (addr(a,1) - addr(b,1)) >>> 0 across all pointer shapes without minting", () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = {
    console, Uint8Array, Int8Array, Uint16Array, Uint32Array, Int32Array, Float64Array, DataView, ArrayBuffer,
  };
  vm.runInNewContext(shimSrc, ctx);
  const rt = ctx.__rt;
  rt._bv_enable;

  // Same-buffer plain Uint8Array and Array must NOT mint synthetic addresses in _addrs
  const u8 = new Uint8Array(64);
  const arr = new Array(32).fill(0);
  const u32 = new Uint32Array(16);
  const heap = rt.alloc(32, 1);
  assert.equal(rt.addr_diff({ $b: u8, $o: 40 }, { $b: u8, $o: 10 }), 30);
  assert.equal(rt.addr_diff({ $b: u8, $o: 10 }, { $b: u8, $o: 40 }), (-30) >>> 0);
  assert.equal(rt._addrs.has(u8), false, "addr_diff must not mint _addrs for plain Uint8Array");
  assert.equal(rt.addr_diff({ $b: arr, $o: 12 }, { $b: arr, $o: 3 }), 9);
  assert.equal(rt._addrs.has(arr), false, "addr_diff must not mint _addrs for plain Array");
  assert.equal(rt.addr_diff({ $b: heap.$b, $o: 20 }, { $b: heap.$b, $o: 5 }), 15);
  assert.equal(rt._addrs.has(heap.$b), false, "addr_diff must not mint _addrs for byte-heap Array");
  assert.equal(rt.addr_diff({ $b: u32, $o: 16, $s: 4 }, { $b: u32, $o: 4, $s: 4 }), 12);
  assert.equal(rt._addrs.has(u32), false, "addr_diff must not mint _addrs for same-scale TypedArray");

  // Exhaustive equivalence check against ((addr(a, 1) >>> 0) - (addr(b, 1) >>> 0)) >>> 0
  const evSub = rt._element_view(u8, 4, 16, 1);
  const evArr = rt._element_view(arr, 2, 8, 4);
  const boxedEv = rt.box(evArr);
  const dang = rt._dangling(8);
  const bv = rt.scale_scalar({ $b: u32, $o: 0 }, 4, "u32");
  const rows = [[1, 2], [3, 4]];
  const flat = rt._flatten_view(rows, 2);
  const obj = { first: 1, second: 2 };
  const pref = rt.prefix({ $b: [obj], $o: 0 }, "first", 8);

  const pairs = [
    [{ $b: u8, $o: 25 }, { $b: u8, $o: 7 }],
    [{ $b: u8, $o: 0 }, { $b: u8, $o: 5 }],
    [{ $b: u8, $o: -3 }, { $b: u8, $o: 2 }],
    [{ $b: arr, $o: 9 }, { $b: arr, $o: 1 }],
    [{ $b: heap.$b, $o: 16 }, { $b: heap.$b, $o: 4 }],
    [{ $b: u32, $o: 12, $s: 4 }, { $b: u32, $o: 4, $s: 4 }],
    [{ $b: u8, $o: 8, $es: 4 }, { $b: u8, $o: 2, $es: 4 }],
    [{ $b: u8, $o: 8, $w: 4 }, { $b: u8, $o: 0 }],
    [{ $b: evSub, $o: 6 }, { $b: u8, $o: 4 }],
    [{ $b: evArr, $o: 3 }, { $b: evArr, $o: 1 }],
    [boxedEv, { $b: arr, $o: 2 }],
    [{ $b: dang.$b, $o: 10 }, dang],
    [{ $b: bv.$b, $o: 8 }, { $b: bv.$b, $o: 2 }],
    [{ $b: flat, $o: 3 }, { $b: flat, $o: 1 }],
    [pref, { $b: [obj], $o: 0 }],
    [1024, 512],
    [null, null],
    [undefined, undefined],
    [{ $b: u8, $o: 1 }, { $b: arr, $o: 1 }],
  ];
  for (const [a, b] of pairs) {
    const got = rt.addr_diff(a, b);
    const exp = (((rt.addr(a, 1) >>> 0) - (rt.addr(b, 1) >>> 0)) >>> 0);
    assert.equal(got, exp);
  }
  rt.dealloc(heap, 32, 1);
});

test("v6 Track 1A: fmt_float_fixed non-BigInt fast path matches exact round-half-to-even and slice_sort reuses scratch refs", () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = {
    console, Uint8Array, Uint32Array, Int32Array, Float64Array, DataView, ArrayBuffer,
  };
  vm.runInNewContext(shimSrc, ctx);
  const rt = ctx.__rt;

  // 1. fmt_float_fixed ties, boundary values, near-ties, signPlus, -0, non-finite
  const exactCases = [
    [NaN, 2, false, "NaN"],
    [Infinity, 2, false, "inf"],
    [Infinity, 2, true, "+inf"],
    [-Infinity, 2, false, "-inf"],
    [0, 0, false, "0"],
    [-0, 0, false, "-0"],
    [-0, 2, false, "-0.00"],
    [0, 2, true, "+0.00"],
    [0.5, 0, false, "0"],
    [1.5, 0, false, "2"],
    [2.5, 0, false, "2"],
    [3.5, 0, false, "4"],
    [1.25, 1, false, "1.2"],
    [1.75, 1, false, "1.8"],
    [0.005, 2, false, "0.01"], // binary64(0.005) > 0.005
    [9.9995, 3, false, "9.999"], // binary64(9.9995) = 9.99949999999999938... < 9.9995
    [9.9996, 3, false, "10.000"],
    [3.14159, 2, false, "3.14"],
    [3.14159, 2, true, "+3.14"],
    [-12345.6789, 3, false, "-12345.679"],
    // High-magnitude exact halfway tie at prec=6 where scaled > 2^53 (must fall back to BigInt -> round half to even)
    [(2 ** 45 + 1) * 2 ** -7, 6, false, "274877906944.007812"],
    [(2 ** 45 + 3) * 2 ** -7, 6, false, "274877906944.023438"],
  ];
  for (const [val, prec, sp, exp] of exactCases) {
    assert.equal(rt.fmt_float_fixed(val, prec, sp), exp, `fmt_float_fixed(${val}, ${prec}, ${sp})`);
  }

  // 2. slice_sort (!isIndirect) with Int32Array + 2 scratch refs: TypedArray, plain Array, stability, off>0, panic safety, re-entrancy
  const u32 = new Uint32Array([99, 5, 1, 8, 3, 2, 7, 4, 6, 0, 11, 10, 15, 12, 14, 13, 19, 16, 18, 17, 77]);
  const cmpU32 = (_fn, a, b) => a.$b[a.$o] < b.$b[b.$o];
  rt.slice_sort_val(u32, 1, 19, null, cmpU32);
  assert.equal(u32[0], 99);
  assert.equal(u32[20], 77);
  assert.deepEqual(Array.from(u32.slice(1, 20)), [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);

  // Stability on plain Array with !isIndirect (e.g. packed tuples / direct values)
  const items = [];
  for (let i = 0; i < 40; i++) items.push({ key: i % 5, id: i });
  rt.slice_sort_val(items, 0, items.length, null, (_fn, a, b) => a.$b[a.$o].key < b.$b[b.$o].key);
  for (let i = 1; i < items.length; i++) {
    assert.ok(
      items[i - 1].key < items[i].key ||
        (items[i - 1].key === items[i].key && items[i - 1].id < items[i].id),
      "slice_sort (!isIndirect) must preserve stability",
    );
  }

  // Panic safety: throwing comparator leaves buf completely untouched
  const orig = new Uint32Array([9, 3, 7, 1, 5, 2, 8, 4, 6, 0, 11, 10, 15, 12, 14, 13, 19, 16, 18, 17]);
  const snap = orig.slice();
  let calls = 0;
  assert.throws(() => {
    rt.slice_sort_val(orig, 0, orig.length, null, (_fn, a, b) => {
      if (++calls === 25) throw new Error("boom");
      return a.$b[a.$o] < b.$b[b.$o];
    });
  }, /boom/);
  assert.deepEqual(Array.from(orig), Array.from(snap));

  // Re-entrancy: nested slice_sort inside comparator must not clobber outer scratch refs
  const outer = new Uint32Array([4, 2, 5, 1, 3]);
  const inner = new Uint32Array([30, 10, 20]);
  rt.slice_sort_val(outer, 0, outer.length, null, (_fn, a, b) => {
    rt.slice_sort_val(inner, 0, inner.length, null, cmpU32);
    return a.$b[a.$o] < b.$b[b.$o];
  });
  assert.deepEqual(Array.from(outer), [1, 2, 3, 4, 5]);
  assert.deepEqual(Array.from(inner), [10, 20, 30]);
});

test("v6 Track 2C: t_*_blk helpers, t_realloc_ta_checked _blk preservation, dealloc/t_dealloc_maybe view unwrapping, and lazy _scalar_view_of", () => {
  // 1. Fresh context verifies `_scalar_views` and `_scalar_view_of` start null until `_scalar_view` is called.
  const freshCtx = { console };
  vm.runInNewContext(readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8"), freshCtx);
  const frt = freshCtx.__rt;
  assert.equal(frt._scalar_views, null);
  assert.equal(frt._scalar_view_of, null);

  // 2. t_box_new_blk (scalar u32) registers _blk with sk="u32", aliases scale_scalar(), and deallocs cleanly.
  const bScalar = frt.t_box_new_blk(0x11223344, 4, "u32");
  assert.equal(bScalar.$b[0], 0x11223344);
  assert.equal(frt._blk_get(bScalar.$b).es, 4);
  assert.equal(frt._blk_get(bScalar.$b).sk, "u32");
  assert.equal(frt._blk_get(bScalar.$b).fresh, false);
  const bv = frt.scale_scalar(bScalar, 4, "u32");
  assert.equal(bv.$b[0], 0x44);
  assert.equal(bv.$b[3], 0x11);
  // dealloc directly on the byte view unwraps cleanly without unscale
  frt.dealloc(bv, 4, 4);
  assert.equal(frt._blk_get(bScalar.$b), undefined);
  assert.equal(bScalar.$b[frt._freed], true);
  // Also verify dealloc directly on a scaled `$s` pointer
  const bScaled = frt.t_box_new_blk(0x55667788, 4, "u32");
  frt.dealloc(frt.scale(bScaled, 4), 4, 4);
  assert.equal(frt._blk_get(bScaled.$b), undefined);

  // 3. t_box_new_blk with ind1=true preserves live JS Array across unscale_1_ind.
  const indObj = { v: 7 };
  const bInd1 = frt.t_box_new_blk(indObj, 1, undefined, true);
  assert.equal(frt._blk_get(bInd1.$b).ind1, true);
  const unscaledInd1 = frt.unscale_1_ind(bInd1, () => ({ v: 0 }));
  assert.equal(unscaledInd1.$b, bInd1.$b);
  assert.equal(unscaledInd1.$b[0], indObj);
  frt.t_dealloc_maybe(bInd1);
  assert.equal(frt._blk_get(bInd1.$b), undefined);

  // 4. t_box_new_blk_tracked registers both _blk and _boxes.
  const trackedObj = { a: 1, b: 2 };
  const bTracked = frt.t_box_new_blk_tracked(trackedObj, 8);
  assert.equal(frt._boxes.get(trackedObj), bTracked);
  assert.equal(frt.ptr_eq(bTracked, trackedObj), true);
  frt.dealloc(bTracked, 8, 8);
  assert.equal(frt._blk_get(bTracked.$b), undefined);

  // 5. t_alloc_ta_blk / t_alloc_arr_blk cap === 0 return dangling aligned pointers (not heap blocks).
  const dTa = frt.t_alloc_ta_blk(0, 4, "u32");
  assert.equal(frt.addr(dTa, 4), 4);
  assert.equal(frt._blk_get(dTa.$b), undefined);
  const dArr = frt.t_alloc_arr_blk(0, 16, 8);
  assert.equal(frt.addr(dArr, 16), 8);
  assert.equal(frt._blk_get(dArr.$b), undefined);

  // 6. t_alloc_ta_blk + t_realloc_ta_checked preserves _blk across TypedArray growth!
  const ta = frt.t_alloc_ta_blk(4, 4, "u32");
  assert.equal(ta.$b.constructor.name, "Uint32Array");
  ta.$b[0] = 10; ta.$b[3] = 40;
  const taGrown = frt.t_realloc_ta_checked(ta, 4, 8, 4);
  assert.equal(taGrown.$b.constructor.name, "Uint32Array");
  assert.equal(taGrown.$b.length, 8);
  assert.equal(taGrown.$b[0], 10);
  assert.equal(taGrown.$b[3], 40);
  assert.equal(ta.$b[frt._freed], true);
  assert.equal(frt._blk_get(taGrown.$b).bytes, 32);
  frt.dealloc(taGrown, 32, 4);
  assert.equal(frt._blk_get(taGrown.$b), undefined);

  // 7. dealloc & t_dealloc_maybe unwrap _scalar_view, _sign_view (TypedArray + Array Proxy),
  //    _element_view, _flatten_view, and $pr prefix wrappers directly (and release minted addrs).
  // 7a. _scalar_view over t_alloc_ta_blk(u8)
  const u8Blk = frt.t_alloc_ta_blk(16, 0);
  const scView = frt.unscale_scalar(u8Blk, 4, () => 0, "u32");
  assert.notEqual(frt._scalar_view_of, null);
  frt.dealloc(scView, 16, 1);
  assert.equal(frt._blk_get(u8Blk.$b), undefined);

  // 7b. _sign_view Proxy over plain heap Array releases minted address on dealloc!
  const plainBytes = frt.alloc(8, 1);
  const mintedAddr = frt.addr(plainBytes, 1);
  const signedProxy = frt.byte_sign(plainBytes, true);
  assert.notEqual(signedProxy.$b, plainBytes.$b);
  frt.dealloc(signedProxy, 8, 1);
  assert.equal(frt._blk_get(plainBytes.$b), undefined);
  assert.equal(plainBytes.$b[frt._freed], true);
  const recycled = frt.alloc(8, 1);
  assert.equal(frt.addr(recycled, 1), mintedAddr, "dealloc via sign-view Proxy must release minted address");
  frt.dealloc(recycled, 8, 1);

  // 7c. _sign_view over TypedArray + t_dealloc_maybe
  const u8Sign = frt.t_alloc_ta_blk(8, 0);
  const i8View = frt.byte_sign(u8Sign, true);
  frt.t_dealloc_maybe(i8View);
  assert.equal(frt._blk_get(u8Sign.$b), undefined);

  // 7d. $pr prefix wrapper + _element_view + non-heap fast-return
  const arrBlk = frt.t_alloc_arr_blk(4, 8, 8);
  const elemView = { $b: frt._element_view(arrBlk.$b, 0, 2, 8), $o: 0 };
  frt.t_dealloc_maybe({ $pr: elemView, $ps: 8 });
  assert.equal(frt._blk_get(arrBlk.$b), undefined);
  // Plain non-heap pointer is a silent no-op in t_dealloc_maybe.
  frt.t_dealloc_maybe({ $b: [1, 2, 3], $o: 0 });

  // 8. retype_rc eagerly registers hdr in _boxes and tail_ref tolerates _boxes === null.
  const rcRaw = frt.alloc(16, 4);
  const rcFat = frt.retype_rc(rcRaw, () => ({ strong: 1, weak: 1 }), 4, 2);
  assert.equal(frt._boxes.get(rcFat.$p.$b[0]), rcFat.$p);
  frt.dealloc(rcFat.$p, 16, 4);
  const nullBoxCtx = { console };
  vm.runInNewContext(readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8"), nullBoxCtx);
  nullBoxCtx.__rt._boxes = null;
  const hdr = { strong: 1 };
  const tr = nullBoxCtx.__rt.tail_ref({ $p: { $b: [hdr], $o: 0 }, $m: 3 });
  assert.equal(tr.$p, hdr);
  assert.equal(tr.$m, 3);
});

test("v6 Track 2C: zero-alloc small-slice slice_sort (!isIndirect, len <= 16) preserves stability, interior mutability, re-entrancy, and permutation on throw", () => {
  const cmpNum = (_fn, a, b) => a.$b[a.$o] < b.$b[b.$o];

  // 1. All boundary lengths (3..=17) on TypedArray and plain Array with non-zero off + sentinels.
  for (const len of [3, 4, 5, 8, 15, 16, 17]) {
    const vals = Array.from({ length: len }, (_, i) => ((i * 7 + 3) % len));
    const ta = new Uint32Array([777, ...vals, 888]);
    rt.slice_sort_val(ta, 1, len, null, cmpNum);
    assert.equal(ta[0], 777);
    assert.equal(ta[len + 1], 888);
    assert.deepEqual(Array.from(ta.slice(1, len + 1)), [...vals].sort((x, y) => x - y));

    // Already-sorted and reverse-sorted slices.
    rt.slice_sort_val(ta, 1, len, null, cmpNum);
    assert.deepEqual(Array.from(ta.slice(1, len + 1)), [...vals].sort((x, y) => x - y));
    const rev = new Int32Array([999, ...Array.from({ length: len }, (_, i) => len - i), -999]);
    rt.slice_sort_val(rev, 1, len, null, cmpNum);
    assert.equal(rev[0], 999);
    assert.equal(rev[len + 1], -999);
    assert.deepEqual(Array.from(rev.slice(1, len + 1)), Array.from({ length: len }, (_, i) => i + 1));

    // Stability on plain Array with duplicate keys.
    const pad = { key: -1, id: -1 };
    const objs = Array.from({ length: len }, (_, i) => ({ key: (len - i) % 4, id: i }));
    const arr = [pad, ...objs, pad];
    rt.slice_sort_val(arr, 1, len, null, (_fn, a, b) => a.$b[a.$o].key < b.$b[b.$o].key);
    assert.equal(arr[0], pad);
    assert.equal(arr[len + 1], pad);
    for (let i = 2; i <= len; i++) {
      const p = arr[i - 1], c = arr[i];
      assert.ok(p.key < c.key || (p.key === c.key && p.id < c.id), `unstable at len=${len}, i=${i}`);
    }
  }

  // 2. Interior mutability through comparator refs persists after rotation.
  const cells = [
    { k: 3, touches: 0 },
    { k: 1, touches: 0 },
    { k: 2, touches: 0 },
    { k: 1, touches: 0 },
  ];
  rt.slice_sort_val(cells, 0, cells.length, null, (_fn, a, b) => {
    a.$b[a.$o].touches += 1;
    b.$b[b.$o].touches += 1;
    return a.$b[a.$o].k < b.$b[b.$o].k;
  });
  assert.deepEqual(cells.map((c) => c.k), [1, 1, 2, 3]);
  assert.ok(cells.every((c) => c.touches > 0));

  // 3. Throwing comparator at every comparison step keeps buf[off..off+len] an exact valid permutation.
  const base = [99, 7, 2, 6, 1, 5, 3, 4, 0, 88];
  const expectedMultiset = base.slice(1, 9).sort((x, y) => x - y);
  for (let throwAt = 1; throwAt <= 20; throwAt++) {
    const buf = base.slice();
    let seen = 0;
    try {
      rt.slice_sort_val(buf, 1, 8, null, (_fn, a, b) => {
        if (++seen === throwAt) throw new Error("mid-throw");
        return a.$b[a.$o] < b.$b[b.$o];
      });
    } catch (e) {
      assert.match(String(e), /mid-throw/);
    }
    assert.equal(buf[0], 99);
    assert.equal(buf[9], 88);
    assert.deepEqual(buf.slice(1, 9).sort((x, y) => x - y), expectedMultiset, `corrupted permutation at throwAt=${throwAt}`);
  }
});

test("unscale_pod_scalar views 1-byte buffers without disturbing hashbrown split blocks and stays fail-closed on wider blocks", () => {
  const groupDag = [3, ["s", [], [0, "_0", 0, 1]]];

  // 1. hashbrown-style split-region 1-byte heap block: 16 bytes of 4-byte buckets + 16 bytes of ctrl tags.
  const raw = rt.alloc(32, 8);
  for (let i = 16; i < 32; i++) raw.$b[i] = 0xff;
  rt._blk_get(raw.$b).fresh = false;
  const ctrl = { $b: raw.$b, $o: 16 };

  // Casting ctrl to `*const Group(u64)` BEFORE bucket split init must NOT poison `block.split`.
  const gPtr = rt.unscale_pod_scalar(ctrl, 8, 1, "u64", groupDag);
  assert.equal(rt._blk_get(raw.$b).split, undefined);
  assert.equal(gPtr.$b[gPtr.$o]._0, 0xffffffffffffffffn);

  // `erase_indirect` + `addr` matches ctrl's exact byte address and 8-byte alignment.
  const erased = rt.erase_indirect(gPtr, 8);
  assert.equal(rt.addr(erased, 1) >>> 0, rt.addr(ctrl, 1) >>> 0);
  assert.equal((rt.addr(erased, 1) & 7) >>> 0, 0);

  // Bucket region still initializes cleanly as 4-byte split prefix, and ctrl cast still works after split.
  const buckets = rt.unscale({ $b: raw.$b, $o: 16 }, 4, () => 0);
  buckets.$b[buckets.$o - 1] = 42;
  assert.equal(rt._blk_get(raw.$b).split.es, 4);
  const gPtrAfter = rt.unscale_pod_scalar(ctrl, 8, 1, "u64", groupDag);
  assert.equal(rt.addr(rt.erase_indirect(gPtrAfter, 8), 1) >>> 0, rt.addr(ctrl, 1) >>> 0);
  assert.equal(gPtrAfter.$b[gPtrAfter.$o]._0, 0xffffffffffffffffn);
  rt.dealloc(raw, 32, 8);

  // 2. Fresh heap block retypes into real `{ _0: ... }` storage (no Proxy); alloc_zeroed fills via _dag_init.
  const fresh = rt.alloc(16, 8);
  const typed = rt.unscale_pod_scalar(fresh, 8, 1, "u64", groupDag);
  assert.equal(rt._blk_get(typed.$b).es, 8);
  assert.equal(typed.$b[0], undefined);
  typed.$b[0] = { _0: 12345n };
  assert.equal(typed.$b[0]._0, 12345n);
  rt.dealloc(fresh, 16, 8);

  const zeroed = rt.alloc_zeroed(16, 8);
  const typedZero = rt.unscale_pod_scalar(zeroed, 8, 1, "u64", groupDag);
  assert.equal(rt._blk_get(typedZero.$b).es, 8);
  assert.equal(typedZero.$b[0]._0, 0n);
  rt.dealloc(zeroed, 16, 8);

  // 3. Already-retyped non-1-byte heap block stays fail-closed.
  const wide = rt.alloc(16, 4);
  rt.unscale_scalar(wide, 4, () => 0, "u32");
  assert.throws(
    () => rt.unscale_pod_scalar(wide, 8, 1, "u64", groupDag),
    /already holds 4-byte elements/,
  );
  rt.dealloc(wide, 16, 4);

  // 4. Scaled byte pointer round-trips cleanly back to original Group slot.
  const gArr = [{ _0: 7n }, { _0: 9n }];
  const gScaled = rt.scale({ $b: gArr, $o: 0 }, 8);
  const gBack = rt.unscale_pod_scalar({ $b: gScaled.$b, $o: 8, $s: gScaled.$s }, 8, 1, "u64", groupDag);
  assert.equal(gBack.$b, gArr);
  assert.equal(gBack.$o, 1);
  assert.equal(gBack.$b[gBack.$o]._0, 9n);
});

test("Wave 1A: slice_sort preserves recorded pointer identities and updates _boxes across all buffer types", () => {
  // 1. Direct-element comparator recording `a as *const T` must never observe slots mutating under it.
  for (const len of [2, 8, 16, 32]) {
    const arr = Array.from({ length: len }, (_, i) => (len - i) * 3);
    const ta = new Uint32Array(arr);
    for (const buf of [arr, ta]) {
      const recorded = [];
      rt.slice_sort_val(
        buf,
        0,
        len,
        null,
        (_, a, b) => {
          recorded.push([a, a.$o, b, b.$o]);
          return a.$b[a.$o] < b.$b[b.$o];
        });
      assert.ok(recorded.length > 0);
      for (const [ra, oa, rb, ob] of recorded) {
        assert.equal(ra.$b, buf);
        assert.equal(rb.$b, buf);
        assert.equal(ra.$o, oa, `len=${len}: recorded a.$o mutated from ${oa} to ${ra.$o}`);
        assert.equal(rb.$o, ob, `len=${len}: recorded b.$o mutated from ${ob} to ${rb.$o}`);
      }
      assert.deepEqual(
        Array.from(buf),
        Array.from({ length: len }, (_, i) => (i + 1) * 3),
      );
    }
  }

  // 2. Indirect-element `_boxes` re-indexing for NativeVec, Tier-A t_alloc_arr, and stack arrays (len=2 and len>2).
  for (const len of [2, 6, 20]) {
    // 2a. NativeVec (`nv_zeroed_arr_fn_tracked` + `$es` enrichment from `erase_indirect`)
    let seq = 0;
    const nv = rt.nv_zeroed_arr_fn_tracked(len, 8, 100, () => ({ k: len - seq, id: seq++ }));
    // Enrich one slot with `$es` like `erase_indirect` does.
    rt.erase_indirect({ $b: nv.buf, $o: 1 }, 16);
    rt.slice_sort_ind(nv.buf, 0, len, null, (_, a, b) => a.k < b.k);
    for (let i = 0; i < len; i++) {
      const slot = rt._boxes.get(nv.buf[i]);
      assert.ok(slot !== undefined, `NativeVec len=${len} idx=${i} missing _boxes entry`);
      assert.equal(slot.$b, nv.buf);
      assert.equal(slot.$o, i);
      assert.equal(rt.ptr_eq(nv.buf[i], { $b: nv.buf, $o: i }), true);
    }

    // 2b. Tier-A `t_alloc_z` (non-`_blocks` array with tracked `_boxes`)
    let tSeq = 0;
    const tierA = rt.t_alloc_z(len, true, () => ({ k: (len - tSeq) % 7, id: tSeq++ }), true);
    assert.equal(rt._blk_get(tierA.$b), undefined);
    rt.slice_sort_ind(tierA.$b, 0, len, null, (_, a, b) => a.k < b.k);
    for (let i = 0; i < len; i++) {
      const slot = rt._boxes.get(tierA.$b[i]);
      assert.equal(slot.$b, tierA.$b);
      assert.equal(slot.$o, i);
      assert.equal(rt.ptr_eq(tierA.$b[i], { $b: tierA.$b, $o: i }), true);
    }

    // 2c. Stack array `[Struct; N]` (plain JS array never in `_blocks`)
    const stack = Array.from({ length: len }, (_, i) => ({ k: len - i, id: i }));
    rt.erase_indirect({ $b: stack, $o: 0 }, 8);
    rt.erase_indirect({ $b: stack, $o: len - 1 }, 8);
    rt.slice_sort_ind(stack, 0, len, null, (_, a, b) => a.k < b.k);
    for (let i = 0; i < len; i++) {
      const slot = rt._boxes.get(stack[i]);
      assert.equal(slot.$b, stack);
      assert.equal(slot.$o, i);
      assert.equal(rt.ptr_eq(stack[i], { $b: stack, $o: i }), true);
    }

    // 2d. Untracked NativeVec must NOT get `_boxes` symbols attached during `slice_sort_ind`.
    let uSeq = 0;
    const untracked = rt.nv_zeroed_arr_fn(len, 8, 100, () => ({ k: len - uSeq, id: uSeq++ }));
    rt.slice_sort_ind(untracked.buf, 0, len, null, (_, a, b) => a.k < b.k);
    for (let i = 0; i < len; i++) {
      assert.equal(untracked.buf[i].k, i + 1);
      assert.deepEqual(
        Object.getOwnPropertySymbols(untracked.buf[i]),
        [],
        `untracked NativeVec len=${len} idx=${i} must not attach _boxes symbols`,
      );
      assert.equal(rt._boxes.get(untracked.buf[i]), undefined);
    }
  }

  // 3. Already-sorted slices (len > 16) return cleanly without permuting across val/ind/str.
  const sortedVals = Array.from({ length: 32 }, (_, i) => i * 2);
  let valCmps = 0;
  rt.slice_sort_val(sortedVals, 0, 32, null, (_, a, b) => {
    valCmps++;
    return a.$b[a.$o] < b.$b[b.$o];
  });
  assert.equal(valCmps, 31);
  assert.deepEqual(sortedVals, Array.from({ length: 32 }, (_, i) => i * 2));

  const sortedInds = Array.from({ length: 32 }, (_, i) => ({ k: i >> 1, id: i }));
  let indCmps = 0;
  rt.slice_sort_ind(sortedInds, 0, 32, null, (_, a, b) => {
    indCmps++;
    return a.k < b.k;
  });
  assert.equal(indCmps, 31);
  assert.deepEqual(
    sortedInds.map((x) => x.id),
    Array.from({ length: 32 }, (_, i) => i),
  );

  const sortedStrs = Array.from({ length: 32 }, (_, i) => String(i).padStart(3, "0"));
  rt.slice_sort_str(sortedStrs, 0, 32, false);
  assert.deepEqual(
    sortedStrs,
    Array.from({ length: 32 }, (_, i) => String(i).padStart(3, "0")),
  );

  const sortedNstrs = Array.from({ length: 32 }, (_, i) => ({
    s: String(i).padStart(3, "0"),
    cap: i,
  }));
  rt.slice_sort_str(sortedNstrs, 0, 32, true);
  assert.deepEqual(
    sortedNstrs.map((x) => x.cap),
    Array.from({ length: 32 }, (_, i) => i),
  );
  for (const x of sortedNstrs) {
    assert.deepEqual(Object.getOwnPropertySymbols(x), []);
  }

  // 4. Panic-safe `len <= 16` indirect sort keeps a valid permutation and synced `_boxes` on throw.
  let pSeq = 0;
  const panicVec = rt.nv_zeroed_arr_fn_tracked(8, 8, 100, () => ({ k: 8 - pSeq, id: pSeq++ }));
  let cmpCalls = 0;
  assert.throws(
    () =>
      rt.slice_sort_ind(panicVec.buf, 0, 8, null, (_, a, b) => {
        if (++cmpCalls === 5) throw new Error("boom");
        return a.k < b.k;
      }),
    /boom/,
  );
  assert.deepEqual(
    panicVec.buf.map((x) => x.id).sort((a, b) => a - b),
    [0, 1, 2, 3, 4, 5, 6, 7],
  );
  for (let i = 0; i < 8; i++) {
    const slot = rt._boxes.get(panicVec.buf[i]);
    assert.equal(slot.$b, panicVec.buf);
    assert.equal(slot.$o, i);
  }
});

test("Wave 1A: compare_bytes compares unsigned little-endian bytes for all TypedArrays", () => {
  // 1. Float32Array & Float64Array: -0.0 vs +0.0 unequal; identical NaN bits equal; distinct NaN bits unequal.
  const f32NegZ = new Float32Array([-0.0]);
  const f32PosZ = new Float32Array([+0.0]);
  assert.ok(rt.compare_bytes({ $b: f32NegZ, $o: 0, $s: 4 }, { $b: f32PosZ, $o: 0, $s: 4 }, 4) > 0);
  assert.ok(rt.compare_bytes({ $b: f32PosZ, $o: 0, $s: 4 }, { $b: f32NegZ, $o: 0, $s: 4 }, 4) < 0);

  const f32NaN1 = new Float32Array([NaN]);
  const f32NaN2 = new Float32Array([NaN]);
  assert.equal(rt.compare_bytes({ $b: f32NaN1, $o: 0, $s: 4 }, { $b: f32NaN2, $o: 0, $s: 4 }, 4), 0);

  const f32NanBufA = new ArrayBuffer(4);
  const f32NanBufB = new ArrayBuffer(4);
  new DataView(f32NanBufA).setUint32(0, 0x7fc00001, true);
  new DataView(f32NanBufB).setUint32(0, 0x7fc00002, true);
  assert.ok(
    rt.compare_bytes(
      { $b: new Float32Array(f32NanBufA), $o: 0, $s: 4 },
      { $b: new Float32Array(f32NanBufB), $o: 0, $s: 4 },
      4,
    ) < 0,
  );

  const f64NegZ = new Float64Array([-0.0]);
  const f64PosZ = new Float64Array([+0.0]);
  assert.ok(rt.compare_bytes({ $b: f64NegZ, $o: 0, $s: 8 }, { $b: f64PosZ, $o: 0, $s: 8 }, 8) > 0);
  assert.ok(rt.compare_bytes({ $b: f64PosZ, $o: 0, $s: 8 }, { $b: f64NegZ, $o: 0, $s: 8 }, 8) < 0);
  const f64NaN1 = new Float64Array([NaN]);
  const f64NaN2 = new Float64Array([NaN]);
  assert.equal(rt.compare_bytes({ $b: f64NaN1, $o: 0, $s: 8 }, { $b: f64NaN2, $o: 0, $s: 8 }, 8), 0);
  const f64NanBufA = new ArrayBuffer(8);
  const f64NanBufB = new ArrayBuffer(8);
  new DataView(f64NanBufA).setBigUint64(0, 0x7ff8000000000000n, true);
  new DataView(f64NanBufB).setBigUint64(0, 0xfff8000000000000n, true);
  assert.ok(
    rt.compare_bytes(
      { $b: new Float64Array(f64NanBufA), $o: 0, $s: 8 },
      { $b: new Float64Array(f64NanBufB), $o: 0, $s: 8 },
      8,
    ) < 0,
  );

  // 2. Signed Int8Array: -1 (0xFF) > 0 (0x00), both unscaled and scaled, and mixed with Uint8Array / Array.
  const i8Neg = new Int8Array([-1, 0]);
  const i8Zero = new Int8Array([0, 0]);
  assert.ok(rt.compare_bytes({ $b: i8Neg, $o: 0 }, { $b: i8Zero, $o: 0 }, 2) > 0);
  assert.ok(rt.compare_bytes({ $b: i8Zero, $o: 0 }, { $b: i8Neg, $o: 0 }, 2) < 0);
  assert.ok(rt.compare_bytes({ $b: i8Neg, $o: 0, $s: 1 }, { $b: i8Zero, $o: 0, $s: 1 }, 2) > 0);
  assert.equal(rt.compare_bytes({ $b: i8Neg, $o: 0 }, { $b: new Uint8Array([0xff, 0]), $o: 0 }, 2), 0);
  assert.ok(rt.compare_bytes({ $b: i8Neg, $o: 0 }, { $b: [0, 0], $o: 0 }, 2) > 0);

  // 3. Multi-byte integers: little-endian byte order (`0x0100` = [0x00, 0x01] < `0x0002` = [0x02, 0x00]).
  const u16A = new Uint16Array([0x0100]);
  const u16B = new Uint16Array([0x0002]);
  assert.ok(rt.compare_bytes({ $b: u16A, $o: 0, $s: 2 }, { $b: u16B, $o: 0, $s: 2 }, 2) < 0);
  assert.ok(rt.compare_bytes({ $b: u16B, $o: 0, $s: 2 }, { $b: u16A, $o: 0, $s: 2 }, 2) > 0);

  const i16Neg = new Int16Array([-1]);
  const i16Pos = new Int16Array([1]);
  assert.ok(rt.compare_bytes({ $b: i16Neg, $o: 0, $s: 2 }, { $b: i16Pos, $o: 0, $s: 2 }, 2) > 0);

  const u32A = new Uint32Array([0x01000000]);
  const u32B = new Uint32Array([0x00000002]);
  assert.ok(rt.compare_bytes({ $b: u32A, $o: 0, $s: 4 }, { $b: u32B, $o: 0, $s: 4 }, 4) < 0);

  const i32Neg = new Int32Array([-1]);
  const i32Zero = new Int32Array([0]);
  assert.ok(rt.compare_bytes({ $b: i32Neg, $o: 0, $s: 4 }, { $b: i32Zero, $o: 0, $s: 4 }, 4) > 0);

  const bi64Neg = new BigInt64Array([-1n]);
  const bi64Zero = new BigInt64Array([0n]);
  assert.ok(rt.compare_bytes({ $b: bi64Neg, $o: 0, $s: 8 }, { $b: bi64Zero, $o: 0, $s: 8 }, 8) > 0);
  const bu64A = new BigUint64Array([0x0100n]);
  const bu64B = new BigUint64Array([0x0002n]);
  assert.ok(rt.compare_bytes({ $b: bu64A, $o: 0, $s: 8 }, { $b: bu64B, $o: 0, $s: 8 }, 8) < 0);

  // 4. Non-zero subarray byteOffset, slow-path _element_view, and mixed TypedArray vs plain Array.
  const backing = new Float64Array([1.0, -0.0, NaN, 2.0]);
  const subA = backing.subarray(1, 3);
  const subB = new Float64Array([+0.0, NaN]);
  assert.ok(rt.compare_bytes({ $b: subA, $o: 0, $s: 8 }, { $b: subB, $o: 0, $s: 8 }, 16) > 0);
  assert.equal(rt.compare_bytes({ $b: subA, $o: 8, $s: 8 }, { $b: subB, $o: 8, $s: 8 }, 8), 0);

  const evA = rt._element_view(backing, 1, 2, 8);
  assert.ok(rt.compare_bytes({ $b: evA, $o: 0, $s: 8 }, { $b: subB, $o: 0, $s: 8 }, 16) > 0);
  assert.equal(rt.compare_bytes({ $b: evA, $o: 8, $s: 8 }, { $b: subB, $o: 8, $s: 8 }, 8), 0);
  assert.ok(rt.compare_bytes({ $b: f64NegZ, $o: 0, $s: 8 }, { $b: [+0.0], $o: 0, $s: 8 }, 8) > 0);
  assert.equal(rt.compare_bytes({ $b: f64NaN1, $o: 0, $s: 8 }, { $b: [NaN], $o: 0, $s: 8 }, 8), 0);
  assert.ok(rt.compare_bytes({ $b: [-0.0], $o: 0, $s: 8 }, { $b: [+0.0], $o: 0, $s: 8 }, 8) > 0);
  assert.equal(rt.compare_bytes({ $b: [NaN], $o: 0, $s: 8 }, { $b: [NaN], $o: 0, $s: 8 }, 8), 0);
});

test("Wave 1A: __proto__ and Object.prototype pollution hazards are guarded across shim helpers", () => {
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = vm.createContext({ console, Uint8Array, Int8Array, Uint32Array, DataView, ArrayBuffer });
  vm.runInContext(shimSrc, ctx);
  vm.runInContext(
    `
    Object.prototype.pollutedScalar = "EVIL";
    Object.prototype.pollutedObj = { evil: 1 };
    `,
    ctx,
  );
  const prt = ctx.__rt;
  const makeObj = () => vm.runInContext("({})", ctx);
  const protoOf = (o) => vm.runInContext("Object.getPrototypeOf", ctx)(o);
  const objProto = vm.runInContext("Object.prototype", ctx);
  const hasOwn = (o, k) => vm.runInContext("Object.prototype.hasOwnProperty", ctx).call(o, k);

  // 1. overwrite never copies enumerable Object.prototype properties and safely writes own __proto__.
  const t1 = vm.runInContext("({ a: 1, oldKey: 2 })", ctx);
  const v1 = vm.runInContext('({ a: 10, ["__proto__"]: 42 })', ctx);
  prt.overwrite(t1, v1);
  assert.equal(hasOwn(t1, "pollutedScalar"), false);
  assert.equal(hasOwn(t1, "pollutedObj"), false);
  assert.equal(hasOwn(t1, "oldKey"), false);
  assert.equal(hasOwn(t1, "__proto__"), true);
  assert.equal(t1.__proto__, 42);
  assert.equal(protoOf(t1), objProto);

  // 2. _put / _put_tracked never overwrite Object.prototype.pollutedObj.
  const t2 = makeObj();
  prt._put(t2, "pollutedObj", { clean: 9 });
  assert.equal(objProto.pollutedObj.evil, 1);
  assert.equal(hasOwn(t2, "pollutedObj"), true);
  assert.equal(t2.pollutedObj.clean, 9);
  const t3 = makeObj();
  prt._put_tracked(t3, "pollutedObj", { clean: 11 });
  assert.equal(objProto.pollutedObj.evil, 1);
  assert.equal(t3.pollutedObj.clean, 11);

  // 3. copy, copy_nonoverlapping, write_bytes, write_array, write_byte, write_byte_at, _field_view, _byte_store
  for (const fn of ["copy", "copy_nonoverlapping"]) {
    const dst = makeObj();
    const src = vm.runInContext('({ ["__proto__"]: 77 })', ctx);
    prt[fn]({ $b: dst, $o: "__proto__" }, { $b: src, $o: "__proto__" }, 1, undefined, true);
    assert.equal(protoOf(dst), objProto);
    assert.equal(hasOwn(dst, "__proto__"), true);
    assert.equal(dst.__proto__, 77);
  }
  const cnoDst = makeObj();
  prt.copy_nonoverlapping({ $b: cnoDst, $o: "__proto__" }, { $b: [{ v: 5 }], $o: 0 }, 8);
  assert.equal(protoOf(cnoDst), objProto);
  assert.equal(hasOwn(cnoDst, "__proto__"), true);
  assert.equal(cnoDst.__proto__.v, 5);

  const wbObj = makeObj();
  prt.write_bytes({ $b: wbObj, $o: "__proto__" }, 0x33, 1);
  assert.equal(protoOf(wbObj), objProto);
  assert.equal(hasOwn(wbObj, "__proto__"), true);
  assert.equal(wbObj.__proto__, 0x33);

  const waObj = makeObj();
  prt.write_array({ $b: waObj, $o: "__proto__" }, [1, 2, 3]);
  assert.equal(protoOf(waObj), objProto);
  assert.equal(hasOwn(waObj, "__proto__"), true);
  assert.deepEqual(waObj.__proto__, [1, 2, 3]);

  const wbyteObj = makeObj();
  prt.write_byte({ $b: wbyteObj, $o: "__proto__" }, 99);
  assert.equal(protoOf(wbyteObj), objProto);
  assert.equal(hasOwn(wbyteObj, "__proto__"), true);
  assert.equal(wbyteObj.__proto__, 99);

  const fvObj = makeObj();
  const fv = prt._field_view(fvObj, "__proto__");
  assert.equal(fv[0], undefined);
  fv[0] = 123;
  assert.equal(protoOf(fvObj), objProto);
  assert.equal(hasOwn(fvObj, "__proto__"), true);
  assert.equal(fv[0], 123);

  const bsObj = makeObj();
  prt._byte_store(bsObj, "__proto__", 0, { kind: "u", bits: 32, size: 4 }, 0x78);
  assert.equal(protoOf(bsObj), objProto);
  assert.equal(hasOwn(bsObj, "__proto__"), true);
  assert.equal(bsObj.__proto__, 0x78);

  // 4. union_field guards "__proto__", "toString", and polluted Object.prototype keys.
  const uObj = makeObj();
  const uProto = prt.union_field(uObj, "__proto__", false);
  assert.notEqual(uProto, objProto);
  assert.equal(protoOf(uObj), objProto);
  assert.equal(hasOwn(uObj, "__proto__"), true);
  assert.equal(uObj.__proto__, uProto);
  const uStr = prt.union_field(uObj, "toString", false);
  assert.equal(typeof uStr, "object");
  assert.equal(hasOwn(uObj, "toString"), true);
  const uPol = prt.union_field(uObj, "pollutedObj", false);
  assert.notEqual(uPol, objProto.pollutedObj);
  assert.equal(hasOwn(uObj, "pollutedObj"), true);

  // 5. _dag_init, _dag_clone, _dag_write_byte, _dag_write_elem, _dag_alias, _dag_alias_elem, pod_init_*
  const dag = [0, ["s", ["__proto__"], [0, "x", 0, 1]]];
  const dInit = prt._dag_init(dag, 1);
  assert.equal(protoOf(dInit), objProto);
  assert.equal(hasOwn(dInit, "__proto__"), true);
  assert.equal(dInit.__proto__, undefined);

  const dagVal = [0, ["s", [], [0, "__proto__", 0, 1]]];
  const dVal = prt._dag_init(dagVal, 1);
  assert.equal(protoOf(dVal), objProto);
  assert.equal(hasOwn(dVal, "__proto__"), true);
  assert.equal(dVal.__proto__, 0);
  const dClone = prt._dag_clone(dagVal, 1, dVal);
  assert.equal(protoOf(dClone), objProto);
  assert.equal(hasOwn(dClone, "__proto__"), true);
  assert.equal(dClone.__proto__, 0);

  const dwbObj = makeObj();
  prt._dag_write_byte(dagVal, 1, dwbObj, "__proto__", 0, 0x5a);
  assert.equal(protoOf(dwbObj), objProto);
  assert.equal(hasOwn(dwbObj, "__proto__"), true);
  assert.equal(dwbObj.__proto__.__proto__, 0x5a);

  const dweObj = makeObj();
  prt._dag_write_elem(dagVal, 1, dweObj, "__proto__", 0, 0x6b);
  assert.equal(protoOf(dweObj), objProto);
  assert.equal(hasOwn(dweObj, "__proto__"), true);
  assert.equal(dweObj.__proto__.__proto__, 0x6b);

  const pirObj = makeObj();
  const pirVal = prt.pod_init_ref({ $b: pirObj, $o: "__proto__" }, dagVal);
  assert.equal(protoOf(pirObj), objProto);
  assert.equal(hasOwn(pirObj, "__proto__"), true);
  assert.equal(pirObj.__proto__, pirVal);
});

test("bstr_to_lowercase/bstr_to_uppercase handle ASCII, Unicode, surrogate pairs, and minimalShim", () => {
  assert.equal(rt.bstr_out(rt.bstr_to_lowercase(rt.bstr_in("Hello WORLD 123"))), "hello world 123");
  assert.equal(rt.bstr_out(rt.bstr_to_uppercase(rt.bstr_in("Hello world 123"))), "HELLO WORLD 123");
  assert.equal(rt.bstr_out(rt.bstr_to_lowercase(rt.bstr_in("ΟΣ ΟΣΑ Σ"))), "ος οσα σ");
  assert.equal(rt.bstr_out(rt.bstr_to_uppercase(rt.bstr_in("tschüß"))), "TSCHÜSS");
  assert.equal(rt.bstr_out(rt.bstr_to_lowercase(rt.bstr_in("A\uD800B\uDC00C😀D"))), "a\uFFFDb\uFFFDc😀d");
  assert.equal(rt.bstr_out(rt.bstr_to_uppercase(rt.bstr_in("a\uD800b\uDC00c😀d"))), "A\uFFFDB\uFFFDC😀D");
  assert.equal(rt.host_str_to_lowercase("Hello WORLD 123"), "hello world 123");
  assert.equal(rt.host_str_to_uppercase("tschüß"), "TSCHÜSS");

  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const extracted = minimalShim(["__rt.bstr_to_lowercase(s); __rt.bstr_to_uppercase(s);"], shimSrc);
  assert.ok(extracted.names.includes("bstr_to_lowercase"));
  assert.ok(extracted.names.includes("bstr_to_uppercase"));
  assert.ok(extracted.names.includes("bstr_in"));
  assert.ok(extracted.names.includes("bstr_out"));
});

test("Wave 1A: MIRES-021 large alloc_zeroed (160 MiB) succeeds cleanly across read/write/retype/realloc/dealloc", () => {
  const N = 160 << 20; // 160 MiB (> 2^27 V8 boxed JS Array limit)
  const p = rt.alloc_zeroed(N, 1);
  assert.equal(p.$b instanceof Uint8Array, true);
  assert.equal(p.$b.length, N);
  assert.equal(p.$b[0], 0);
  assert.equal(p.$b[N - 1], 0);

  // Read/write/copy/write_bytes/compare_bytes/pod_view at tail of 160 MiB buffer.
  p.$b[0] = 0x11;
  p.$b[N - 1] = 0x22;
  assert.equal(p.$b[0], 0x11);
  assert.equal(p.$b[N - 1], 0x22);
  rt.write_bytes({ $b: p.$b, $o: N - 4 }, 0x7a, 4);
  assert.deepEqual(Array.from(p.$b.subarray(N - 4, N)), [0x7a, 0x7a, 0x7a, 0x7a]);
  const cmpBuf = new Uint8Array([0x7a, 0x7a, 0x7a, 0x7a]);
  assert.equal(rt.compare_bytes({ $b: p.$b, $o: N - 4 }, { $b: cmpBuf, $o: 0 }, 4), 0);
  const pv = rt.pod_view(p, (b) => b + 1, (v) => v - 1);
  assert.equal(pv.$b[N - 1], 0x7b);
  pv.$b[N - 1] = 0x43;
  assert.equal(p.$b[N - 1], 0x42);
  rt.dealloc(p, N, 1);
  assert.equal(p.$b[rt._freed], true);

  // Zero-copy retyping on 160 MiB alloc_zeroed for u8, i8, and u32 without RangeError/OOM.
  const pU8 = rt.alloc_zeroed(N, 1);
  const uU8 = rt.unscale_scalar(pU8, 1, () => 0, "u8");
  assert.equal(uU8.$b, pU8.$b);
  assert.equal(uU8.$b[N - 1], 0);
  rt.dealloc(uU8, N, 1);

  const pI8 = rt.alloc_zeroed(N, 1);
  const uI8 = rt.unscale_scalar(pI8, 1, () => 0, "i8");
  assert.equal(uI8.$b instanceof Int8Array, true);
  assert.equal(uI8.$b.length, N);
  uI8.$b[N - 1] = -5;
  assert.equal(uI8.$b[N - 1], -5);
  rt.dealloc(uI8, N, 1);

  const pU32 = rt.alloc_zeroed(N, 4);
  const uU32 = rt.unscale_scalar(pU32, 4, () => 0, "u32");
  assert.equal(uU32.$b instanceof Uint32Array, true);
  assert.equal(uU32.$b.length, N / 4);
  assert.equal(uU32.$b[N / 4 - 1], 0);
  uU32.$b[N / 4 - 1] = 0xdeadbeef;
  assert.equal(uU32.$b[N / 4 - 1], 0xdeadbeef);
  rt.dealloc(uU32, N, 4);

  // Exact MIRES-021 size (129 MiB) + realloc + dealloc.
  const M = 129 << 20;
  const p129 = rt.alloc_zeroed(M, 1);
  assert.equal(p129.$b[M - 1], 0);
  const pShrunk = rt.realloc(p129, M, 1, 64);
  assert.equal(pShrunk.$b.length, 64);
  rt.dealloc(pShrunk, 64, 1);
});

test("NativeVec/NativeString capacity overflow panics under unwind mode, aborts in no_std, and try_reserve catches OOM", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const makeRt = () => {
    const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
    vm.runInContext(shimSource, ctx);
    return ctx.__rt;
  };
  // Unwind mode (full shim has `_unwind_panic = true`): catchable via `js_catch_unwind`.
  const rtLocal = makeRt();
  for (const fn of [
    () => rtLocal.nv_with_cap_arr(0xffffffff, 4, 0x1fffffff),
    () => rtLocal.nv_reserve_arr({ buf: [], len: 0 }, 0, 0xffffffff, 4, false, 0x1fffffff),
    () => rtLocal.nstr_with_cap(0xffffffff),
    () => rtLocal.nstr_reserve({ s: "a", cap: 1 }, 0xffffffff),
    () => rtLocal.nstr_repeat("a", 0xffffffff),
    () => rtLocal.nstr_repeat("a", 0x3fffffff), // triggers V8 Invalid string length RangeError -> catchable panic
  ]) {
    const res = rtLocal.js_catch_unwind(fn, 0);
    assert.equal(res.ok, false);
    assert.equal(rtLocal.is_panic(res.error), true);
    assert.equal(rtLocal.is_abort(res.error), false);
    assert.match(res.error.message, /capacity overflow/);
  }

  // Abort / `#![no_std]` mode (`_unwind_panic = null`): throws uncatchable abort.
  const rtAbort = makeRt();
  rtAbort._unwind_panic = null;
  for (const fn of [
    () => rtAbort.nv_with_cap_u8(0xffffffff, 0x7fffffff),
    () => rtAbort.nstr_with_cap(0xffffffff),
    () => rtAbort.nstr_repeat("a", 0xffffffff),
  ]) {
    assert.throws(fn, (e) => rtAbort.is_abort(e) && /capacity overflow/.test(e.message));
  }

  // `nv_try_reserve_ta` and `nv_try_reserve_arr` catch OOM/invalid-length `RangeError` and return `false`.
  // `0x100000000000` (17.6T elements) exceeds V8/JSC/SM max TypedArray length immediately without allocating.
  const vTa = { buf: rtLocal._nv_et(7), len: 0 };
  assert.equal(rtLocal.nv_try_reserve_ta(vTa, 0, 0x100000000000, 4, true, 7, 0x100000000000), false);
  const vArr = { buf: rtLocal._nv_ea(4), len: 0 };
  // Array length >= 2^32 triggers RangeError in `new Array(next)` when `maxElems` allows it.
  assert.equal(rtLocal.nv_try_reserve_arr(vArr, 0, 0x100000000, 4, true, 0x100000000), false);
});

test("compare_bytes same-buffer Int8Array unsigned order, slice_sort_str _boxes on NativeVec, and host async unwind/abort safety", async () => {
  // 7a. `compare_bytes` same-buffer `Int8Array` compares unsigned bytes (`0x80` = -128 > `0x7f` = 127).
  const i8 = new Int8Array([-128, 127, -1, 0]);
  assert.ok(rt.compare_bytes({ $b: i8, $o: 0 }, { $b: i8, $o: 1 }, 1) > 0);
  assert.ok(rt.compare_bytes({ $b: i8, $o: 1 }, { $b: i8, $o: 0 }, 1) < 0);
  assert.ok(rt.compare_bytes({ $b: i8, $o: 2 }, { $b: i8, $o: 3 }, 1) > 0);
  assert.equal(rt.compare_bytes({ $b: i8, $o: 0 }, { $b: i8, $o: 0 }, 4), 0);

  // 7b. `slice_sort_str` updates `_boxes` on non-block `NativeVec<String>` across len=2, <=16, and >16.
  for (const n of [2, 6, 20]) {
    const items = Array.from({ length: n }, (_, i) => ({
      s: String(n - i).padStart(2, "0"),
      cap: 2,
    }));
    for (let i = 0; i < n; i++) {
      rt._boxes.set(items[i], { $b: items, $o: i, $es: 12 });
    }
    rt.slice_sort_str(items, 0, n, true);
    for (let i = 0; i < n; i++) {
      assert.equal(items[i].s, String(i + 1).padStart(2, "0"));
      const slot = rt._boxes.get(items[i]);
      assert.equal(slot.$b, items);
      assert.equal(slot.$o, i);
      assert.equal(slot.$es, 12);
    }
  }

  // 7c. `host_spawn` saves/restores unwind depth in `try/finally` and skips `drop` on `is_abort`.
  const ukey = Symbol.for("mires.unwind-state.v1");
  const prevUst = globalThis[ukey];
  try {
    globalThis[ukey] = { d: 3 };
    let spawnDrops = 0;
    assert.throws(
      () =>
        rt.host_spawn(
          { tag: "fut" },
          () => {
            globalThis[ukey].d = 9;
            throw new Error("panic-like");
          },
          () => {
            spawnDrops++;
          },
        ),
      /panic-like/,
    );
    assert.equal(spawnDrops, 1);
    assert.equal(globalThis[ukey].d, 3);

    let abortDrops = 0;
    assert.throws(
      () =>
        rt.host_spawn(
          { tag: "fut" },
          () => {
            rt.js_abort("fatal in spawn");
          },
          () => {
            abortDrops++;
          },
        ),
      (e) => rt.is_abort(e),
    );
    assert.equal(abortDrops, 0, "host_spawn must not run Drop on compiler abort");
    assert.equal(globalThis[ukey].d, 3);

    // 7d. `host_future_promise` skips `drop` on `is_abort` and restores lazily created unwind state.
    delete globalThis[ukey];
    let promiseAbortDrops = 0;
    await assert.rejects(
      rt.host_future_promise(
        { tag: "pfut" },
        () => {
          globalThis[ukey] = { d: 5 };
          rt.js_abort("fatal in promise");
        },
        () => {
          promiseAbortDrops++;
        },
      ),
      (e) => rt.is_abort(e),
    );
    assert.equal(promiseAbortDrops, 0, "host_future_promise must not run Drop on compiler abort");
    assert.equal(globalThis[ukey].d, 0, "lazily created unwind state must be restored to 0");
  } finally {
    if (prevUst === undefined) delete globalThis[ukey];
    else globalThis[ukey] = prevUst;
  }
});

test("NativeString amortized capacity growth (BUG-UPSTREAM-008)", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
  vm.runInContext(shimSource, ctx);
  const localRt = ctx.__rt;

  // Matches upstream src/tools/miri/tests/pass/heap.rs + clear() preservation.
  const s = { s: "", cap: 0 };
  localRt.nstr_push(s, "");
  assert.equal(s.s, "");
  assert.equal(s.cap, 0, "empty push into empty String must stay cap 0");

  localRt.nstr_push(s, "foobar");
  assert.equal(s.s.length, 6);
  assert.equal(s.cap, 8);

  s.s = "";
  assert.equal(s.cap, 8, "clear() must retain amortized capacity 8");

  localRt.nstr_push(s, "foobar");
  assert.equal(s.cap, 8);
  localRt.nstr_push(s, "baz");
  assert.equal(s.s.length, 9);
  assert.equal(s.cap, 16);

  // Pre-sized with_capacity(4) stays 4 while len <= 4, then doubles to 8.
  const s2 = localRt.nstr_with_cap(4);
  localRt.nstr_push(s2, "ok");
  assert.equal(s2.cap, 4);
  localRt.nstr_push(s2, "!!!");
  assert.equal(s2.s.length, 5);
  assert.equal(s2.cap, 8);

  // nstr_grow updates cap after direct .s assignment (replace_range / clone_from).
  const s3 = { s: "hello!", cap: 0 };
  localRt.nstr_grow(s3);
  assert.equal(s3.cap, 8);

  // nstr_reserve uses amortized RawVec growth and rejects > isize::MAX.
  const s4 = { s: "", cap: 0 };
  localRt.nstr_reserve(s4, 3);
  assert.equal(s4.cap, 8);
  localRt.nstr_reserve(s4, 9);
  assert.equal(s4.cap, 16);
  assert.throws(() => localRt.nstr_reserve(s4, 2147483648));
});

test("nv_from_raw_ta and nv_from_raw_arr preserve buffer pointer identity across conversions", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  for (const enableBv of [false, true]) {
    const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
    vm.runInContext(shimSource, ctx);
    const localRt = ctx.__rt;
    if (!enableBv) localRt._bv = null;
    assert.equal(localRt._bv !== null, enableBv);

    // 1. Box<[usize]> (JS Array) -> nv_from_raw_ta (Uint32Array): ptr_eq, addr (post-mint),
    //    offset_from, ptr_cmp, and $pr cast wrappers all agree.
    const arr = [1, 2, 3];
    const srcPtr = { $b: arr, $o: 0 };
    const boxedSrcPtr = localRt.box(arr);
    const vec = localRt.nv_from_raw_ta(srcPtr, 3, 3, 4);
    assert.equal(vec.buf.constructor.name, "Uint32Array");
    assert.deepEqual(Array.from(vec.buf), [1, 2, 3]);
    const sinkPtr = { $b: vec.buf, $o: 0 };

    assert.equal(localRt.ptr_eq(srcPtr, sinkPtr), true, `enableBv=${enableBv}: ptr_eq(src, sink)`);
    assert.equal(localRt.ptr_eq(sinkPtr, srcPtr), true, `enableBv=${enableBv}: ptr_eq(sink, src)`);
    assert.equal(localRt.ptr_eq(boxedSrcPtr, sinkPtr), true, `enableBv=${enableBv}: ptr_eq(boxedSrc, sink)`);
    assert.equal(
      localRt.ptr_eq({ $b: arr, $o: 2 }, { $b: vec.buf, $o: 2 }),
      true,
      `enableBv=${enableBv}: non-zero element offset ptr_eq`,
    );
    assert.equal(
      localRt.ptr_eq({ $b: arr, $o: 0 }, { $b: vec.buf, $o: 1 }),
      false,
      `enableBv=${enableBv}: differing offsets must not match`,
    );
    assert.equal(
      localRt.ptr_eq(localRt.erase(srcPtr, 4), localRt.erase(sinkPtr, 4)),
      true,
      `enableBv=${enableBv}: cast::<()> ($pr) ptr_eq`,
    );
    assert.equal(localRt.addr(srcPtr, 4), localRt.addr(sinkPtr, 4), `enableBv=${enableBv}: post-mint addr`);
    assert.equal(localRt.addr(boxedSrcPtr, 4), localRt.addr(sinkPtr, 4), `enableBv=${enableBv}: boxed addr`);
    assert.equal(
      localRt.addr({ $b: vec.buf, $o: 2 }, 4) - localRt.addr(srcPtr, 4),
      8,
      `enableBv=${enableBv}: element stride after conversion`,
    );
    assert.equal(localRt.offset_from({ $b: vec.buf, $o: 2 }, srcPtr), 2);
    assert.equal(localRt.ptr_cmp(srcPtr, sinkPtr, 4), 0);
    assert.equal(localRt.ptr_cmp(srcPtr, { $b: vec.buf, $o: 1 }, 4), -1);

    // 2. Reallocation creates a distinct backing buffer whose pointer no longer equals srcPtr.
    assert.equal(localRt.nv_try_reserve_ta(vec, 3, 1, 4, false, 4, 536870911), true);
    assert.equal(
      localRt.ptr_eq(srcPtr, { $b: vec.buf, $o: 0 }),
      false,
      `enableBv=${enableBv}: reallocation must break pointer identity`,
    );

    // 3. Pre-minted address (before nv_from_raw_ta) + resolve_addr transfer to the live TypedArray.
    const arr2 = [10, 20, 30];
    const src2 = { $b: arr2, $o: 0 };
    localRt.resolve_addr(0, 4); // activate _need_live_addrs
    const preAddr = localRt.addr(src2, 4);
    const vec2 = localRt.nv_from_raw_ta(src2, 3, 3, 4);
    const sink2 = { $b: vec2.buf, $o: 0 };
    assert.equal(localRt.addr(sink2, 4), preAddr, `enableBv=${enableBv}: pre-minted addr transferred`);
    assert.equal(localRt.addr(src2, 4), preAddr, `enableBv=${enableBv}: pre-minted src addr stable`);
    assert.equal(localRt.ptr_eq(preAddr, sink2), true, `enableBv=${enableBv}: ptr_eq(num, sink)`);
    assert.equal(localRt.ptr_eq(preAddr, src2), true, `enableBv=${enableBv}: ptr_eq(num, src)`);
    const resolved = localRt.resolve_addr(preAddr + 8, 4);
    assert.equal(resolved.$b, vec2.buf, `enableBv=${enableBv}: resolve_addr points to live TypedArray`);
    assert.equal(resolved.$o, 2);

    // 4. Chained conversion (Array -> Uint32Array -> Array via nv_from_raw_arr) stays transitive.
    const vec3 = localRt.nv_from_raw_arr(sink2, 3, 3, 4);
    assert.ok(Array.isArray(vec3.buf));
    const sink3 = { $b: vec3.buf, $o: 0 };
    assert.equal(localRt.ptr_eq(src2, sink3), true, `enableBv=${enableBv}: transitive ptr_eq`);
    assert.equal(localRt.addr(sink3, 4), preAddr, `enableBv=${enableBv}: transitive addr`);
  }
});

test("unwindow and unwindow_slice preserve scaled ZST-array field offsets without NaN", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  for (const enableBv of [false, true]) {
    const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
    vm.runInContext(shimSource, ctx);
    const localRt = ctx.__rt;
    if (!enableBv) localRt._bv = null;

    // 1. Exact arrayvec<i32, 0> pattern: scaled ZST array field at byte offset 4 of boxed struct.
    const self = { len: 0, xs: undefined };
    const boxedSelf = localRt.box(self);
    const base = localRt.addr(boxedSelf, 4);
    const scaled = { $b: boxedSelf.$b, $o: 4, $s: 4 };

    const sl = localRt.unwindow_slice(scaled, 0);
    assert.equal(sl.$l, 0);
    assert.equal(sl.$o, 0);
    assert.equal(sl.$s, undefined);
    assert.equal(localRt.ptr_eq(scaled, sl), true);
    assert.equal(localRt.addr({ $b: sl.$b, $o: sl.$o, $l: 0 }, 4), base + 4);
    const erased = localRt.erase(sl, 4, "i32");
    assert.equal(localRt.addr(erased, 1), base + 4, `enableBv=${enableBv}: erased addr must be base+4`);
    assert.equal(localRt.addr(erased, 1) & 3, 0, `enableBv=${enableBv}: erased addr must stay 4-aligned`);
    assert.equal(localRt.ptr_is_null(erased, 1), false, `enableBv=${enableBv}: erased ptr must be non-null`);
    assert.equal(localRt.ptr_align_mask(erased, 1, 3), 0);

    // 2. Direct unwindow(p, 0) and unwindow(p) on scaled non-array pointer keep byte offset intact.
    const uw0 = localRt.unwindow(scaled, 0);
    const uwUndef = localRt.unwindow(scaled);
    assert.equal(localRt.addr(uw0, 4), base + 4);
    assert.equal(localRt.addr(uwUndef, 4), base + 4);
    assert.equal(localRt.ptr_is_null(uw0, 4), false);

    // 3. Unscaled boxed non-array with non-zero offset never produces NaN offset.
    const unscaledBoxed = { $b: boxedSelf.$b, $o: 2 };
    const uwUnscaled = localRt.unwindow(unscaledBoxed);
    assert.equal(Number.isNaN(uwUnscaled.$o), false);
    assert.equal(uwUnscaled.$o, 0);

    // 4. Non-boxed non-array buffer with non-zero offset never produces NaN offset.
    const uwPlain = localRt.unwindow({ $b: [self, { len: 1, xs: undefined }], $o: 1 });
    assert.equal(Number.isNaN(uwPlain.$o), false);
    assert.equal(uwPlain.$o, 0);

    // 5. Numeric-buffer slot through unwindow_slice stays valid.
    const numSl = localRt.unwindow_slice({ $b: 4096, $o: 0 }, 0);
    assert.equal(numSl.$b, 4096);
    assert.equal(numSl.$o, 0);
    assert.equal(numSl.$l, 0);
    assert.equal(localRt.addr(numSl, 4), 4096);
  }
});

test("pod_byte_array_ref/view, pod_elem_array_ref/view, and pod_unbyte_view work on string-keyed field slots", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  for (const enableBv of [false, true]) {
    const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
    vm.runInContext(shimSource, ctx);
    const localRt = ctx.__rt;
    if (!enableBv) localRt._bv = null;

    // 1. Exact hmac/streebog pattern: GenericArray<u8, U64> tracked as a parent struct field.
    const block = { arr: Array.from({ length: 64 }, (_, i) => (i * 5) & 255) };
    const parent = { pos: 0, block };
    localRt._track_field(parent, "block", 8, 72);
    const byteDag = [0, ["a", 0, 1, 64], ["s", [], [0, "arr", 1, 64]]];

    const byteRef = localRt.pod_byte_array_ref(block, 64, byteDag, false);
    assert.notEqual(byteRef, undefined);
    assert.equal(byteRef.length, 64);
    assert.equal(byteRef[0], 0);
    assert.equal(byteRef[7], 35);
    byteRef[7] = 0xcd;
    assert.equal(block.arr[7], 0xcd);

    // Signed byte view on the same field slot does not collide with unsigned cache entry.
    const signedRef = localRt.pod_byte_array_ref(block, 64, byteDag, true);
    assert.equal(signedRef[7], -51);

    // Whole-field replacement on parent stays live-aliased through byteRef.
    const replacement = { arr: Array.from({ length: 64 }, (_, i) => (200 - i) & 255) };
    parent.block = replacement;
    assert.equal(byteRef[0], 200);
    assert.equal(byteRef[7], 193);

    // Direct pod_byte_array_view on string-keyed field slot supports reads, writes, whole-slot
    // overwrite, and exact field address preservation.
    const fieldSlot = { $b: parent, $o: "block", $f: 1, $bo: 8, $ps: 72 };
    const viewSlot = localRt.pod_byte_array_view(fieldSlot, 64, byteDag, false);
    assert.equal(viewSlot.$b[viewSlot.$o][3], 197);
    assert.equal(localRt.addr(viewSlot, 64), localRt.addr(fieldSlot, 64));
    const overwritten = Array.from({ length: 64 }, (_, i) => i & 255);
    viewSlot.$b[viewSlot.$o] = overwritten;
    assert.equal(parent.block.arr[12], 12);
    assert.equal(parent.block.arr[63], 63);

    // Sibling field with a different layout on the same parent never collides in cache.
    const sibling = { a: 0x11, b: 0x22, c: 0x33, d: 0x44 };
    parent.other = sibling;
    localRt._track_field(parent, "other", 72, 76);
    const otherDag = [0, ["s", [], [0, "a", 0, 1], [1, "b", 0, 1], [2, "c", 0, 1], [3, "d", 0, 1]]];
    const otherRef = localRt.pod_byte_array_ref(sibling, 4, otherDag, false);
    assert.deepEqual([otherRef[0], otherRef[1], otherRef[2], otherRef[3]], [0x11, 0x22, 0x33, 0x44]);

    // 2. pod_elem_array_ref / pod_elem_array_view on string-keyed field slot.
    const eBlock = { arr: [10, 20, 30, 40] };
    const eParent = { head: 1, block: eBlock };
    localRt._track_field(eParent, "block", 4, 20);
    const elemDag = [0, ["a", 0, 1, 4], ["s", [], [0, "arr", 1, 4]]];
    const elemRef = localRt.pod_elem_array_ref(eBlock, 4, elemDag);
    assert.notEqual(elemRef, undefined);
    assert.equal(elemRef.length, 4);
    assert.equal(elemRef[1], 20);
    elemRef[1] = 222;
    assert.equal(eBlock.arr[1], 222);

    const eFieldSlot = { $b: eParent, $o: "block", $f: 1, $bo: 4, $ps: 20 };
    const eViewSlot = localRt.pod_elem_array_view(eFieldSlot, 4, elemDag);
    assert.equal(eViewSlot.$b[eViewSlot.$o][1], 222);
    assert.equal(localRt.addr(eViewSlot, 16), localRt.addr(eFieldSlot, 16));

    // 3. pod_unbyte_view on string-keyed 1-byte field slot and round-trip from keyed pod_byte_view.
    const byteHolder = { pad: 0, raw: 0x5a };
    const wrapDag = [0, ["s", [], [0, "_0", 0, 1]]];
    const unbyteSlot = localRt.pod_unbyte_view({ $b: byteHolder, $o: "raw", $bo: 1 }, 1, wrapDag);
    assert.equal(unbyteSlot.$b[unbyteSlot.$o]._0, 0x5a);
    unbyteSlot.$b[unbyteSlot.$o]._0 = 0x7e;
    assert.equal(byteHolder.raw, 0x7e);

    const pbv = localRt.pod_byte_view({ $b: parent, $o: "other", $f: 1 }, 4, otherDag, false);
    const roundTrip = localRt.pod_unbyte_view(pbv, 4, otherDag);
    assert.equal(roundTrip.$b, parent);
    assert.equal(roundTrip.$o, "other");
  }
});

test("Proxy _scalar_view + block.sv inline cache preserves exact LE byte aliasing across split layouts, realloc, and multi-kind views", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
  vm.runInContext(shimSource, ctx);
  const localRt = ctx.__rt;
  // Simulate hashbrown RawTable<u32> layout: 16 bytes buckets [0..16) + 12 bytes ctrl [16..28) = 28 bytes.
  const raw = localRt.alloc(28, 8);
  const ctrl = { $b: raw.$b, $o: 16 };
  localRt.write_bytes(ctrl, 0xff, 12);
  // First unscale_scalar caches u32 Proxy view directly on block.sv/block.svk.
  const u32a = localRt.unscale_scalar(ctrl, 4, () => 0, "u32");
  const u32b = localRt.unscale_scalar(ctrl, 4, () => 0, "u32");
  assert.equal(u32a.$b, u32b.$b, "repeat unscale_scalar must hit block.sv cache");
  assert.equal(u32a.$o, 4);
  assert.equal(u32a.$b.length, 7);
  // Backwards bucket write (hashbrown bucket(0) = ctrl.sub(1)) aliases raw bytes [12..16).
  u32a.$b[u32a.$o - 1] = 0x12345678;
  assert.deepEqual(Array.from(raw.$b.slice(12, 16)), [0x78, 0x56, 0x34, 0x12]);
  // Forward read AT ctrl offset (index 4 = [16..20)) observes the 0xff control bytes exactly!
  assert.equal(u32a.$b[u32a.$o], 0xffffffff);
  // Second distinct kind on the same block (u16) and unaligned phase (@1) work without colliding.
  const u16v = localRt.unscale_scalar({ $b: raw.$b, $o: 12 }, 2, () => 0, "u16");
  assert.equal(u16v.$b[u16v.$o], 0x5678);
  assert.equal(u16v.$b[u16v.$o + 1], 0x1234);
  const phase1 = localRt.unscale_scalar({ $b: raw.$b, $o: 13 }, 2, () => 0, "u16");
  assert.equal(phase1.$b[phase1.$o], 0x3456);
  // Realloc grows the underlying array in place and Proxy.length updates automatically.
  const grown = localRt.realloc(raw, 28, 8, 44);
  assert.equal(u32a.$b.length, 11);
  u32a.$b[10] = 0xdeadbeef;
  assert.deepEqual(Array.from(grown.$b.slice(40, 44)), [0xef, 0xbe, 0xad, 0xde]);
  assert.equal(localRt.addr({ $b: u32a.$b, $o: 3 }, 4), localRt.addr({ $b: grown.$b, $o: 12 }, 1));
  localRt.dealloc(grown, 44, 8);
  assert.equal(u32a.$b.length, 0);
  // Cached _unwind_state preserves cross-helper depth updates.
  assert.equal(localRt.js_unwind_depth(), 0);
  localRt.js_set_unwind_depth(2);
  assert.equal(localRt.js_unwind_depth(), 2);
  localRt.js_set_unwind_depth(0);
});

test("World-2 fixed-length linear ArrayBuffer heap, >16B align, ptr_mask, ptr_bitop, rc_str_from_raw, and elision", async () => {
  // 1. Minimal-shim tree-shaking: plain World-1 alloc/Vec elides `_w2` and pulls zero `w2_*` code.
  const shimSrc = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const minW1 = minimalShim([], shimSrc, {
    module: true,
    direct: ["alloc", "alloc_zeroed", "realloc", "dealloc", "copy", "offset", "addr"],
  });
  assert.equal(minW1.source.includes("_w2_enable"), false);
  assert.equal(minW1.source.includes("w2_alloc"), false);
  assert.equal(minW1.source.includes("const $rt__w2 = null;"), true);

  // 2. World-1 over-aligned >16B alloc honors 64B and 4096B synthetic alignment.
  const a64 = rt.alloc(32, 64);
  assert.equal(rt.addr(a64, 1) % 64, 0);
  rt.dealloc(a64, 32, 64);
  const a8k = rt.alloc(16, 8192);
  assert.equal(rt.addr(a8k, 1) % 8192, 0);
  rt.dealloc(a8k, 16, 8192);

  // 3. World-2 Fixed-Length Linear ArrayBuffer: ThinBox 64B align, bumpalo mixed-width, realloc, grow, handles, UAF abort.
  const pThin = rt.w2_alloc(80, 64);
  assert.equal((pThin | 0) < 0, true);
  assert.equal(pThin % 64, 0);
  rt.w2_store_i32(pThin, 0x12345678); // 4B vtable header
  rt.w2_store_f64(rt.offset(pThin, 64, 1), Math.PI); // 64B-aligned payload in same block
  assert.equal(rt.w2_load_i32(pThin), 0x12345678);
  assert.equal(rt.w2_load_f64(rt.offset(pThin, 64, 1)), Math.PI);

  // Unaligned reads/writes & 64-bit load/store (ES2018-safe)
  const pMixed = rt.w2_alloc_zeroed(64, 16);
  assert.equal(rt.w2_load_u32(pMixed), 0);
  rt.w2_store_i32(rt.offset(pMixed, 3, 1), -0x1234567); // unaligned i32!
  assert.equal(rt.w2_load_i32(rt.offset(pMixed, 3, 1)), -0x1234567);
  const bigVal = BigInt("0x1122334455667788");
  rt.w2_store_i64(rt.offset(pMixed, 8, 1), bigVal);
  assert.equal(rt.w2_load_u64(rt.offset(pMixed, 8, 1)), bigVal);

  // Fixed-length ArrayBuffer growth (>128 KiB) preserves data & stays fixed-length (never RAB)
  const pGrow = rt.w2_alloc(200000, 4096);
  assert.equal(pGrow % 4096, 0);
  rt.w2_store_i32(rt.offset(pGrow, 199996, 1), 0x55aa55aa);
  assert.equal(rt.w2_load_i32(rt.offset(pGrow, 199996, 1)), 0x55aa55aa);
  assert.equal(rt._w2.u8.buffer.resizable, false);

  // Zero-copy World-1/World-2 fixed Uint8Array slice boundary + copy + write_bytes + compare_bytes
  rt.write_bytes(pMixed, 0x41, 8);
  const sl = rt.slice_from_parts(pMixed, 8, 1);
  assert.equal(sl.$b instanceof Uint8Array, true);
  assert.equal(sl.$b[sl.$o], 0x41);
  assert.equal(rt.compare_bytes(pMixed, { $b: new Uint8Array([0x41, 0x41, 0x41, 0x41]), $o: 0 }, 4), 0);

  // GC Handle slab & Shadow stack
  const hid = rt.w2_halloc({ msg: "ok" });
  assert.equal(rt.w2_hget(hid).msg, "ok");
  rt.w2_hdrop(hid);
  const mark = rt.w2_sp_mark();
  const spPtr = rt.w2_sp_push(32, 16);
  assert.equal(spPtr % 16, 0);
  rt.w2_store_i32(spPtr, 987654);
  assert.equal(rt.w2_load_i32(spPtr), 987654);
  rt.w2_sp_pop(mark);
  assert.equal(rt.w2_sp_mark(), mark);

  // Realloc + Dealloc + Fail-closed double-free abort
  const pRe = rt.w2_realloc(pMixed, 64, 16, 128);
  assert.equal(rt.w2_load_u8(pRe), 0x41);
  rt.w2_dealloc(pRe, 128, 16);
  assert.throws(() => rt.w2_dealloc(pRe, 128, 16), /does not name a live allocation/);
  rt.w2_dealloc(pThin, 80, 64);
  rt.w2_dealloc(pGrow, 200000, 4096);

  // 4. ptr_mask & ptr_bitop provenance preservation on BOTH World-2 and World-1 slots
  const pTagW2 = rt.w2_alloc(16, 16);
  rt.w2_store_i32(pTagW2, 4242);
  const taggedW2 = rt.ptr_bitop(1, pTagW2, 3, 4); // OR 3
  assert.equal(taggedW2 & 3, 3);
  const maskedW2 = rt.ptr_mask(taggedW2, ~3, 4);
  assert.equal(maskedW2, pTagW2);
  assert.equal(rt.w2_load_i32(maskedW2), 4242);
  rt.w2_dealloc(pTagW2, 16, 16);

  const slotW1 = { $b: [777, 888], $o: 0 };
  const taggedW1 = rt.ptr_bitop(1, slotW1, 3, 4); // OR 3 on aligned 4B slot
  assert.equal(rt.addr(taggedW1, 4) & 3, 3);
  const restoredW1 = rt.ptr_mask(taggedW1, ~3, 4);
  assert.equal(restoredW1.$b, slotW1.$b);
  assert.equal(restoredW1.$o, 0);
  assert.equal(restoredW1.$s, undefined);
  assert.equal(restoredW1.$b[restoredW1.$o], 777);
  // Byte add/sub (op 4 / op 5) for AtomicPtr::fetch_ptr_add / fetch_byte_add
  const steppedW1 = rt.ptr_bitop(4, slotW1, 4, 4);
  assert.equal(steppedW1.$b, slotW1.$b);
  assert.equal(steppedW1.$o, 1);
  assert.equal(steppedW1.$b[steppedW1.$o], 888);

  // 5. rc_str_from_raw / rc_str_to_raw round-trip & fresh-zeroed retype_rc (arc_doesnt_leak_allocator)
  const rcZeroed = rt.alloc_zeroed(16, 4);
  const reshaped = rt.retype_rc(rcZeroed, () => ({ strong: 1, weak: 1 }), 1, 5);
  assert.equal(reshaped.$p.$b[0].strong, 1);
  assert.equal(reshaped.$p.$b[1], 0);
  const rawStr = rt.rc_str_to_raw(reshaped);
  assert.equal(rawStr.$o, 1);
  assert.equal(rawStr.$l, 5);
  const recovered = rt.rc_str_from_raw({ $b: rawStr.$b, $o: rawStr.$o - 8, $l: rawStr.$l });
  assert.equal(recovered.$p.$b, reshaped.$p.$b);
  assert.equal(recovered.$p.$o, 0);
  assert.equal(recovered.$m, 5);
  assert.throws(() => rt.rc_str_from_raw({ $b: new Uint8Array(4), $o: 0, $l: 4 }), /RcInner<str>/);
  rt.dealloc(reshaped.$p, 16, 4);

  // 6. Multi-region mixed-width heap blocks (upward/downward bump arenas + split->region upgrade),
  //    opaque object-byte copy propagation, write_bytes(0)->retype_rc, and dyn_from_raw backtracking.
  const arena = rt.alloc(256, 16);
  rt.write_byte({ $b: arena.$b, $o: 255 }, 0xab);
  const s32 = rt.unscale_scalar({ $b: arena.$b, $o: 240 }, 4, () => 0, "u32");
  s32.$b[s32.$o] = 0x11223344;
  const s12 = rt.unscale({ $b: arena.$b, $o: 228 }, 12, () => ({ v: 0 }));
  s12.$b[s12.$o] = { v: "str-slot" };
  const s8 = rt.unscale({ $b: arena.$b, $o: 220 }, 8, () => ({ x: 0 }));
  s8.$b[s8.$o] = { x: 99n };
  assert.equal(rt.read_byte({ $b: arena.$b, $o: 255 }, false), 0xab);
  assert.equal(s32.$b[s32.$o], 0x11223344);
  assert.equal(s12.$b[s12.$o].v, "str-slot");
  assert.equal(s8.$b[s8.$o].x, 99n);
  assert.equal(rt.addr(s12, 12), rt.addr(arena, 1) + 228);
  assert.equal(rt.addr(s8, 8), rt.addr(arena, 1) + 220);
  rt.dealloc(arena, 256, 16);

  const gcObj = { tag: 7, payload: { inner: "alive" } };
  const raw1 = new Uint8Array(16);
  const raw2 = new Uint8Array(16);
  const dstSlot = [undefined];
  rt.copy_nonoverlapping({ $b: raw1, $o: 0 }, rt.scale(rt.box(gcObj), 16), 16);
  rt.copy_nonoverlapping({ $b: raw2, $o: 0 }, { $b: raw1, $o: 0 }, 16);
  const dstUninit = rt.uninit_cast({ $b: dstSlot, $o: 0 }, 16, 1);
  rt.copy_nonoverlapping(dstUninit, { $b: raw2, $o: 0 }, 16);
  assert.equal(dstSlot[0].tag, 7);
  assert.equal(dstSlot[0].payload.inner, "alive");

  const zfill = rt.alloc(24, 4);
  rt.write_bytes(zfill, 0, 24);
  const zrc = rt.retype_rc(zfill, () => ({ strong: 1, weak: 1 }), 4, 4);
  assert.equal(zrc.$p.$b[0].strong, 1);
  assert.equal(zrc.$p.$b[1], 0);
  rt.dealloc(zrc.$p, 24, 4);

  const innerHeap = rt.alloc(12, 4);
  const innerTyped = rt.unscale(innerHeap, 12, () => ({ strong: 0, weak: 0, value: 0 }));
  rt._put(innerTyped.$b, innerTyped.$o, { strong: 2, weak: 1, value: 123 }, true);
  const innerRec = innerTyped.$b[innerTyped.$o];
  const fv = rt.unref({ $b: innerRec, $o: "value", $bo: 8 });
  const back = rt.dyn_from_raw({ $b: fv.$b, $o: fv.$o - 8 }, [null, 4, 4]);
  assert.equal(back.$p.$b[back.$p.$o], innerRec);
  assert.equal(rt.ptr_eq(back.$p, innerTyped), true);
  rt.dealloc(back.$p, 12, 4);
});

test("exotic-block fast-path gating: lazy _region_of/_opaque_bytes stay null until triggered and remain sound once active", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
  vm.runInContext(shimSource, ctx);
  const r = ctx.__rt;

  assert.equal(r._region_of, null);
  assert.equal(r._opaque_bytes, null);

  // 1) Plain World-1 fast paths keep `_region_of` and `_opaque_bytes` null.
  const b1 = r.alloc(32, 8);
  const u4 = r.unscale(b1, 4, () => 0);
  u4.$b[0] = 11;
  u4.$b[1] = 22;
  const s1 = r.slice_from_parts(u4, 2);
  assert.equal(s1.$b, u4.$b);
  assert.equal(s1.$o, 0);
  assert.equal(s1.$l, 2);
  const s2 = r.sfp(u4, 2);
  assert.equal(s2.$b, u4.$b);
  assert.equal(r.thin(u4, 4), u4);
  assert.equal(r.ptr_eq(u4, { $b: u4.$b, $o: 0 }), true);
  assert.equal(r.ptr_eq(u4, { $b: u4.$b, $o: 1 }), false);
  const b2 = r.alloc(32, 8);
  const u4b = r.unscale(b2, 4, () => 0);
  r.copy_nonoverlapping(u4b, u4, 2);
  assert.equal(u4b.$b[0], 11);
  assert.equal(u4b.$b[1], 22);
  assert.equal(r._region_of, null);
  assert.equal(r._opaque_bytes, null);

  // 2) Rejected mismatched-width cast over written overlap must NOT dirty `_region_of` or `block.regions`.
  assert.throws(() => r.unscale(b1, 8, () => ({ a: 0, b: 0 })), /already holds 4-byte elements/);
  assert.equal(r._region_of, null);
  assert.equal(r._blk_get(u4.$b).regions, undefined);

  r.t_dealloc_maybe(u4b);
  assert.throws(() => r.dealloc(u4b, 32, 8), /does not name a live heap block/);
  r.dealloc(u4, 32, 8);

  // 3) Activate multi-region on a fresh block: verify `slice_from_parts`, `sfp`, `thin`, `addr`,
  //    `ptr_align_mask`, `ptr_eq`, and `t_dealloc_maybe` through secondary region buffers.
  const arena = r.alloc(64, 16);
  r.write_byte({ $b: arena.$b, $o: 0 }, 0x5a);
  const r4 = r.unscale({ $b: arena.$b, $o: 4 }, 4, () => ({ v: 0 }));
  assert.notEqual(r._region_of, null);
  r4.$b[0] = { v: 123 };
  const r8 = r.unscale({ $b: arena.$b, $o: 16 }, 8, () => ({ x: 0 }));
  r8.$b[0] = { x: 456 };
  assert.equal(r.addr(r4, 4), (r.addr(arena, 1) + 4) >>> 0);
  assert.equal(r.ptr_align_mask(r4, 4, 7), 4);
  assert.equal(r.addr(r8, 8), (r.addr(arena, 1) + 16) >>> 0);
  assert.equal(r.ptr_align_mask(r8, 8, 15), 0);
  assert.equal(r.ptr_eq(r4, { $b: arena.$b, $o: 4 }), true);
  assert.equal(r.ptr_eq(r4, { $b: arena.$b, $o: 8 }), false);
  assert.equal(r.thin(r4, 4), r4);
  const byteTail = r.slice_from_parts({ $b: arena.$b, $o: 32 }, 8, 1);
  byteTail.$b[byteTail.$o] = 0x77;
  assert.equal(r.read_byte({ $b: arena.$b, $o: 32 }, false), 0x77);
  // Deallocate via secondary region buffer using `t_dealloc_maybe`.
  r.t_dealloc_maybe(r8);
  assert.throws(() => r.dealloc(arena, 64, 16), /does not name a live heap block/);

  // 4) `_unscale_refuse_view` activates `_has_exotic_blocks` and keeps `sfp`/`slice_from_parts` fail-closed.
  const ctx2 = vm.createContext({ TextEncoder, TextDecoder, console });
  vm.runInContext(shimSource, ctx2);
  const r2 = ctx2.__rt;
  const plain = { $b: [1, 2, 3], $o: 0 };
  const refused = r2.unscale(plain, 8, null);
  assert.equal(r2.sfp(refused, 0).$l, 0);
  assert.throws(() => r2.sfp(refused, 1), /not a byte view/);
  assert.throws(() => r2.slice_from_parts(refused, 1), /not a byte view/);
  assert.equal(r2.sfp(plain, 3).$b, plain.$b);
});

test("thin bare-object fast path, _offset0_of prefix chains, _boxes FastDirect/NonEnumerable, frozen objects, and polluted prototype", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  for (const fastSym of [false, true]) {
    for (const enableBv of [false, true]) {
      const ctx = vm.createContext({ TextEncoder, TextDecoder, console });
      vm.runInContext(shimSource, ctx);
      const r = ctx.__rt;
      r._fast_sym = fastSym;
      if (!enableBv) r._bv = null;

      // 1) Bare heap-boxed aggregate (`t_box_new_blk_tracked`, `bytes::Shared` pattern):
      //    `thin(shared, 20)` and `thin(shared, 1)` return the exact tracked slot directly.
      const shared = { vec: [1, 2, 3], cap: 3, ref_cnt: { v: { _0: 1 } } };
      const blkSlot = r.t_box_new_blk_tracked(shared, 20);
      assert.equal(r.thin(shared, 20), blkSlot, `fastSym=${fastSym} bv=${enableBv}: thin(shared, 20)`);
      assert.equal(r.thin(shared, 1), blkSlot, `fastSym=${fastSym} bv=${enableBv}: thin(shared, 1)`);

      // 2) Bare untracked aggregate: `thin` boxes once and returns the stable slot.
      const bare = { a: 10, b: 20 };
      const boxed1 = r.thin(bare, 12);
      assert.equal(boxed1.$b[boxed1.$o], bare);
      assert.equal(r.thin(bare, 12), boxed1);

      // 3) Bare aggregate tracked as a parent struct field (`_track_field`):
      //    `thin(child, 12)` returns the field slot; `thin(child, 1)` MUST wrap in `_field_view`.
      const child = { inner: 77 };
      const parent = { head: 1, child };
      assert.equal(r._track_field(parent, "child", 8, 24), child);
      const childThin12 = r.thin(child, 12);
      assert.equal(childThin12.$b, parent);
      assert.equal(childThin12.$o, "child");
      assert.equal(childThin12.$f, 1);
      const childThin1 = r.thin(child, 1);
      assert.equal(childThin1.$o, 0);
      assert.notEqual(childThin1.$b, parent);
      assert.equal(childThin1.$b[0], child);

      // 4) Provenance-less poisoned slot `{ $b: undefined, $o: NaN }` stays unboxed.
      const poisoned = { $b: undefined, $o: NaN };
      assert.equal(r.thin(poisoned, 4), poisoned);

      // 5) `_offset0_of` (`Bytes::from_owner` erased-pointer prefix chain) must NEVER be bypassed.
      const owned = { ref_cnt: { v: { _0: 2 } }, owner: "payload" };
      r.note_prefix(owned, [16, "ref_cnt", 4]);
      const prefixSlot = r.thin(owned, 4);
      assert.equal(prefixSlot.$b, owned);
      assert.equal(prefixSlot.$o, "ref_cnt");
      assert.equal(prefixSlot.$ps, 16);
      assert.equal(prefixSlot.$pr.$b[prefixSlot.$pr.$o], owned);
      // Same or larger size still boxes `owned` itself.
      const fullOwned = r.thin(owned, 16);
      assert.equal(fullOwned.$b[fullOwned.$o], owned);

      // 6) Frozen / sealed / non-extensible objects fall back cleanly to WeakMap `_box_fb`.
      const frozen = Object.freeze({ tag: 42 });
      const sealed = Object.seal({ tag: 43 });
      const fSlot = r.thin(frozen, 8);
      assert.equal(fSlot.$b[fSlot.$o], frozen);
      assert.equal(r.thin(frozen, 8), fSlot);
      assert.equal(r._boxes.has(frozen), true);
      assert.equal(r._boxes.get(frozen), fSlot);
      assert.equal(r._boxes.peek(frozen), fSlot);
      const sArr = [sealed];
      assert.equal(r._track_elem(sArr, 0, 8), sealed);
      assert.equal(r._boxes.get(sealed).$b, sArr);
      assert.equal(r._boxes.get(sealed).$es, 8);
      const fParent = { f: frozen };
      assert.equal(r._track_field(fParent, "f", 4, 16), frozen);
      assert.equal(r._boxes.delete(frozen), true);
      assert.equal(r._boxes.has(frozen), false);

      // 7) Prototype inheritance must not alias `_boxes` slot from a boxed prototype.
      const protoObj = { k: 1 };
      const protoSlot = r.box(protoObj);
      const derived = Object.create(protoObj);
      assert.equal(r._boxes.get(protoObj), protoSlot);
      assert.equal(r._boxes.get(derived), undefined);
      assert.equal(r._boxes.has(derived), false);

      // 8) NonEnumerable mode keeps symbol property non-enumerable for deepStrictEqual / spread.
      if (!fastSym) {
        const plainObj = { x: 1, y: 2 };
        r.box(plainObj);
        assert.deepStrictEqual({ ...plainObj }, { x: 1, y: 2 });
        const syms = Object.getOwnPropertySymbols(plainObj);
        for (const s of syms) {
          assert.equal(Object.getOwnPropertyDescriptor(plainObj, s).enumerable, false);
        }
      }
    }
  }

  // 9) Polluted `Object.prototype` must never leak through `_track_field` or `_boxes`.
  const pCtx = vm.createContext({ TextEncoder, TextDecoder, console });
  vm.runInContext(shimSource, pCtx);
  pCtx.__rt._fast_sym = true;
  vm.runInContext(`
    Object.prototype.ghostField = { leaked: true };
    Object.prototype.data = { polluted: true };
  `, pCtx);
  const pObj = vm.runInContext(`({ real: { v: 9 } })`, pCtx);
  assert.equal(pCtx.__rt._track_field(pObj, "ghostField", 0, 16), undefined);
  assert.equal(pCtx.__rt._track_field(pObj, "data", 0, 16), undefined);
  const real = pCtx.__rt._track_field(pObj, "real", 0, 16);
  assert.equal(real.v, 9);
  assert.equal(pCtx.__rt._boxes.get(real).$b, pObj);
  assert.equal(pCtx.__rt._boxes.get(real).$o, "real");
  // Repeat hit on `_track_field` and `_track_elem` preserves exact slot and updates `$es` / `$bo`.
  assert.equal(pCtx.__rt._track_field(pObj, "real", 0, 16), real);
  const pArr = vm.runInContext(`[{ n: 1 }, { n: 2 }]`, pCtx);
  assert.equal(pCtx.__rt._track_elem(pArr, 1, 1).n, 2);
  assert.equal(pCtx.__rt._boxes.get(pArr[1]).$es, undefined);
  assert.equal(pCtx.__rt._track_elem(pArr, 1, 16).n, 2);
  assert.equal(pCtx.__rt._boxes.get(pArr[1]).$es, 16);
});

test("Track 2.1: hashbrown-style split-block lifecycle runs cleanly under minimalShim with _bv === null", () => {
  const shimSource = readFileSync(new URL("../runtime/shim.js", import.meta.url), "utf8");
  const extracted = minimalShim([], shimSource, {
    direct: [
      "alloc",
      "write_bytes",
      "unscale",
      "read_byte",
      "write_byte",
      "byte_slice_ref",
      "copy_nonoverlapping",
      "scale",
      "ptr_eq",
      "addr",
      "dealloc",
    ],
  });
  assert.equal(extracted.names.includes("_bv_enable"), false, "minimalShim must exclude _bv_enable");
  assert.equal(extracted.names.includes("_byte_view"), false, "minimalShim must exclude _byte_view");
  const ctx = { console };
  vm.runInNewContext(extracted.source, ctx);
  const min = ctx.__rt;
  assert.equal(min._bv, null, "minimalShim without _bv_enable must keep _bv === null");

  // 1. Allocate 96-byte raw block: [0..64) = 8 x 8-byte buckets, [64..96) = 32 ctrl bytes.
  const raw = min.alloc(96, 8);
  const ctrl = { $b: raw.$b, $o: 64 };
  assert.equal(min._blk_get(raw.$b).fresh, true);
  min.write_bytes(ctrl, 0xff, 32);
  assert.equal(min._blk_get(raw.$b).fresh, false);

  // 2. Unscale ctrl back to bucket pointer (`data_end` -> `_split_init`), leaving block.typed undefined.
  const dataEnd = min.unscale(ctrl, 8);
  const blk = min._blk_get(raw.$b);
  assert.equal(blk.typed, undefined);
  assert.equal(blk.es, 1);
  assert.equal(blk.split.es, 8);
  assert.equal(blk.split.pad, 0);
  assert.equal(blk.split.end, 64);
  assert.equal(dataEnd.$o, 8);

  // 3. Store bucket elements and update/read ctrl bytes via write_byte / read_byte / byte_slice_ref.
  dataEnd.$b[0] = { k: "a", v: 1 };
  dataEnd.$b[7] = { k: "z", v: 99 };
  min.write_byte({ $b: raw.$b, $o: 64 }, 0x42);
  assert.equal(min.read_byte({ $b: raw.$b, $o: 64 }), 0x42);
  assert.equal(min.read_byte({ $b: raw.$b, $o: 95 }), 0xff);
  const ctrlSlice = min.byte_slice_ref({ $b: raw.$b, $o: 64, $l: 32 });
  assert.equal(min.read_byte({ $b: ctrlSlice.$b, $o: ctrlSlice.$o }), 0x42);
  assert.equal(min.read_byte({ $b: ctrlSlice.$b, $o: ctrlSlice.$o + 31 }), 0xff);

  // 4. `ptr_eq` and `addr` across split bucket pointer, scaled pointer, and raw byte pointer.
  const bucket0 = { $b: dataEnd.$b, $o: 0 };
  const bucket7 = { $b: dataEnd.$b, $o: 7 };
  assert.equal(min.ptr_eq(dataEnd, ctrl), true);
  assert.equal(min.ptr_eq(ctrl, dataEnd), true);
  assert.equal(min.ptr_eq(bucket0, raw), true);
  assert.equal(min.ptr_eq(bucket7, { $b: raw.$b, $o: 56 }), true);
  assert.equal(min.ptr_eq(bucket7, ctrl), false);
  const scaledBucket7 = min.scale(bucket7, 8);
  assert.equal(min.ptr_eq(scaledBucket7, { $b: raw.$b, $o: 56 }), true);
  assert.equal(min.addr(dataEnd, 8), min.addr(ctrl, 1));
  assert.equal(min.addr(bucket0, 8), min.addr(raw, 1));
  assert.equal(min.addr(bucket7, 8), min.addr({ $b: raw.$b, $o: 56 }, 1));

  // 5. Resize-style copy into a second initialized raw block via `copy_nonoverlapping` (`_split_copy_pair`).
  const raw2 = min.alloc(192, 8);
  const ctrl2 = { $b: raw2.$b, $o: 128 };
  min.write_bytes(ctrl2, 0xff, 64);
  min.copy_nonoverlapping({ $b: raw2.$b, $o: 64 }, raw, 64);
  min.copy_nonoverlapping(ctrl2, ctrl, 32);
  const dataEnd2 = min.unscale(ctrl2, 8);
  assert.equal(dataEnd2.$b[8].k, "a");
  assert.equal(dataEnd2.$b[15].v, 99);
  assert.equal(min.read_byte({ $b: raw2.$b, $o: 128 }), 0x42);

  // 6. Dealloc + use-after-free check.
  min.dealloc(raw, 96, 8);
  min.dealloc(raw2, 192, 8);
  assert.throws(() => min.read_byte(ctrl), /freed/);
});

test("Track 2.1: adversarial in-place retyped fresh-alloc cases (CE 1-8) remain sound under _bv_enable", () => {
  // CE 1: fresh alloc -> unscale (non-scalar) -> byte_slice_ref on pre-retype raw ptr aborts cleanly.
  const a1 = rt.alloc(32, 8);
  const t1 = rt.unscale(a1, 8);
  t1.$b[0] = { x: 1 };
  assert.throws(() => rt.byte_slice_ref({ $b: a1.$b, $o: 0, $l: 8 }), /non-scalar/);
  assert.equal(rt.byte_slice_ref({ $b: a1.$b, $o: 0, $l: 0 }).$l, 0);
  rt.dealloc(a1, 32, 8);

  // CE 2: fresh alloc -> unscale (non-scalar) -> non-zero write_bytes on raw ptr aborts cleanly.
  const a2 = rt.alloc(32, 8);
  rt.unscale(a2, 8);
  assert.throws(() => rt.write_bytes(a2, 0xaa, 8), /non-scalar/);
  rt.dealloc(a2, 32, 8);

  // CE 3: fresh alloc -> unscale (non-scalar) -> copy_nonoverlapping between two retyped raw ptrs.
  const a3 = rt.alloc(16, 8);
  const b3 = rt.alloc(16, 8);
  const ta3 = rt.unscale(a3, 8);
  const tb3 = rt.unscale(b3, 8);
  ta3.$b[0] = { id: 7 };
  ta3.$b[1] = { id: 9 };
  rt.copy_nonoverlapping(b3, a3, 16);
  assert.equal(tb3.$b[0].id, 7);
  assert.equal(tb3.$b[1].id, 9);
  rt.dealloc(a3, 16, 8);
  rt.dealloc(b3, 16, 8);

  // CE 4 & CE 5: fresh alloc -> unscale -> ptr_eq / addr / thin on pre-retype raw ptr.
  const a4 = rt.alloc(24, 8);
  const t4 = rt.unscale(a4, 8);
  assert.equal(rt.ptr_eq(a4, t4), true);
  assert.equal(rt.ptr_eq({ $b: a4.$b, $o: 8 }, { $b: t4.$b, $o: 1 }), true);
  assert.equal(rt.addr(a4, 1), rt.addr(t4, 8));
  assert.equal(rt.addr({ $b: a4.$b, $o: 8 }, 1), rt.addr({ $b: t4.$b, $o: 1 }, 8));
  const th4 = rt.thin({ $b: a4.$b, $o: 16 }, 8);
  assert.equal(th4.$b, t4.$b);
  assert.equal(th4.$o, 2);
  rt.dealloc(a4, 24, 8);

  // CE 6 & CE 7: fresh alloc and alloc_zeroed -> unscale_scalar(u32) -> live byte aliasing via byte_slice_ref / write_byte / read_byte.
  for (const zeroed of [false, true]) {
    const a6 = zeroed ? rt.alloc_zeroed(16, 4) : rt.alloc(16, 4);
    const t6 = rt.unscale_scalar(a6, 4, () => 0, "u32");
    if (zeroed) assert.equal(t6.$b[0], 0);
    t6.$b[0] = 0x11223344;
    const bs6 = rt.byte_slice_ref({ $b: a6.$b, $o: 0, $l: 4 });
    assert.equal(rt.read_byte({ $b: bs6.$b, $o: 0 }), 0x44);
    assert.equal(rt.read_byte({ $b: bs6.$b, $o: 3 }), 0x11);
    rt.write_byte({ $b: a6.$b, $o: 0 }, 0x99);
    assert.equal(t6.$b[0], 0x11223399);
    rt.dealloc(a6, 16, 4);
  }

  // CE 8: fresh alloc -> unscale -> scale(typed, 8) -> ptr_eq / copy_nonoverlapping.
  const a8 = rt.alloc(16, 8);
  const t8 = rt.unscale(a8, 8);
  t8.$b[1] = { tag: 55 };
  const s8 = rt.scale(t8, 8);
  assert.equal(rt.ptr_eq({ $b: s8.$b, $o: 8, $s: s8.$s }, { $b: t8.$b, $o: 1 }), true);
  assert.equal(rt.ptr_eq({ $b: s8.$b, $o: 8, $s: s8.$s }, { $b: a8.$b, $o: 8 }), true);
  rt.dealloc(a8, 16, 8);
});

test("indirect sort permutes live chunks without overwriting unread values", () => {
  for (const len of [2, 3, 16, 17, 33, 60]) {
    for (const width of [2, 4]) {
      const rows = Array.from({ length: len }, (_, i) => [(len - i) % 5, i, i + 1, i + 2].slice(0, width));
      const guard = Array(width).fill(255);
      const expected = [guard, ...rows.slice().sort((a, b) => a[0] - b[0]), guard].flat();
      const storage = [guard, ...rows, guard].flat();
      for (const buf of [storage.slice(), Uint8Array.from(storage), Buffer.from(storage)]) {
        const chunks = rt.chunk_slice({ $b: buf, $o: 0, $w: width }, len + 2, width);
        const first = chunks.$b[1];
        rt.slice_sort_ind(chunks.$b, 1, len, null, (_, a, b) => a[0] < b[0]);
        assert.deepEqual(Array.from(buf), expected);
        assert.equal(first, chunks.$b[1]);
        assert.deepEqual(Array.from(first), expected.slice(width, 2 * width));
      }
    }
  }
});

test("sorting POD array views moves fields without changing their backing objects", () => {
  for (const [view, leaf] of [[rt.pod_byte_array_slice, 0], [rt.pod_elem_array_slice, 1]]) {
    const rows = [{ a: 3, b: 30 }, { a: 1, b: 10 }, { a: 2, b: 20 }];
    const first = rows[0];
    const dag = [leaf, ["s", [], [0, "a", 0, 1], [1, "b", 0, 1]]];
    const slice = view({ $b: rows, $o: 0, $l: 3 }, 2, dag);
    rt.slice_sort_ind(slice.$b, 0, 3, null, (_, a, b) => a[0] < b[0]);
    assert.equal(rows[0], first);
    assert.deepEqual(rows, [{ a: 1, b: 10 }, { a: 2, b: 20 }, { a: 3, b: 30 }]);
  }
});

test("nested chunks move through subslices without cloning reference elements", () => {
  const refs = Array.from({ length: 20 }, (_, i) => [i]);
  const data = refs.slice();
  const pairs = rt.chunk_slice({ $b: data, $o: 0, $w: 2 }, 10, 2).$b;
  const groups = rt.chunk_slice({ $b: pairs, $o: 0, $w: 2 }, 5, 2).$b;
  const middle = rt._element_view(groups, 1, 3);
  rt.slice_sort_ind(middle, 0, 3, null, (_, a, b) => a[0][0][0] > b[0][0][0]);
  for (let i = 0; i < data.length; i++) {
    const group = Math.floor(i / 4);
    const src = group === 0 || group === 4 ? group : 4 - group;
    assert.equal(data[i], refs[src * 4 + i % 4]);
  }
});

test("chunk sort observes comparator writes and preserves them on unwind", () => {
  for (const len of [2, 8, 30]) {
    const data = Array.from({ length: len }, (_, i) => [len - i, 0]).flat();
    const chunks = rt.chunk_slice({ $b: data, $o: 0, $w: 2 }, len, 2).$b;
    assert.throws(() => rt.slice_sort_ind(chunks, 0, len, null, (_, a) => {
      a[1] = 42;
      throw new Error("stop");
    }), /stop/);
    assert.equal(data[3], 42);
    rt.slice_sort_ind(chunks, 0, len, null, (_, a, b) => {
      a[1] = a[0] + 1;
      b[1] = b[0] + 1;
      return a[0] < b[0];
    });
    assert.deepEqual(data, Array.from({ length: len }, (_, i) => [i + 1, i + 2]).flat());
  }
});

test("uninitialized array slots keep their stride, explicit windows still span flat storage", () => {
  const slots = new Array(11);
  for (const len of [1, 5]) {
    const slice = rt.chunk_slice({ $b: slots, $o: 2 }, len, 4);
    assert.equal(slice.$b, slots);
    assert.equal(slice.$o, 2);
    assert.equal(slice.$l, len);
  }
  const flat = new Array(12);
  rt.chunk_slice({ $b: flat, $o: 2, $w: 4 }, 2, 4).$b[1] = [1, 2, 3, 4];
  assert.deepEqual(flat.slice(6, 10), [1, 2, 3, 4]);
  const heap = rt.alloc(16, 1);
  const spare = rt._element_view(heap.$b, 2, 12, 1);
  rt.chunk_slice({ $b: spare, $o: 0 }, 3, 4).$b[1] = [9, 8, 7, 6];
  assert.deepEqual(heap.$b.slice(6, 10), [9, 8, 7, 6]);
  rt.chunk_slice(heap, 3, 4).$b[1] = [4, 3, 2, 1];
  assert.deepEqual(heap.$b.slice(4, 8), [4, 3, 2, 1]);
  rt.dealloc(heap, 16, 1);
  const aggregate = rt.unscale(rt.alloc(12, 4), 4, () => [0, 0, 0, 0], row => row.slice());
  assert.equal(rt.chunk_slice(aggregate, 3, 4).$b, aggregate.$b);
  rt.dealloc(aggregate, 12, 4);
  assert.throws(() => rt.chunk_slice({ $b: slots, $o: 0, $s: 4 }, 2, 4), /holds no/);
  assert.throws(() => rt.chunk_slice({ $b: slots, $o: 9 }, 3, 4), /holds no/);
});
