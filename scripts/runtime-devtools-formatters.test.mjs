import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { parse } from 'acorn';
import { minimalShim } from './test-runtime-shim.mjs';

const shimSource = fs.readFileSync(new URL('../runtime/shim.js', import.meta.url), 'utf8');

function jsonmlText(node) {
  if (node === null || node === undefined) return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (!Array.isArray(node)) return '';
  if (node[0] === 'object') return '<object>';
  let out = '';
  for (let i = 2; i < node.length; i++) {
    out += jsonmlText(node[i]);
  }
  return out;
}

function findObjectNodes(node, out = []) {
  if (!Array.isArray(node)) return out;
  if (node[0] === 'object') {
    out.push(node[1]);
    return out;
  }
  for (let i = 2; i < node.length; i++) {
    findObjectNodes(node[i], out);
  }
  return out;
}

function makeShimContext(source = shimSource, extraGlobals = {}) {
  const ctx = vm.createContext({
    TextEncoder,
    TextDecoder,
    ...extraGlobals,
  });
  vm.runInContext(source, ctx);
  return ctx;
}

test('ES2018 syntax, zero transitive deps, and 0-byte tree-shaking for release/unrelated bundles', () => {
  parse(shimSource, { ecmaVersion: 2018 });

  // Unrelated programs MUST NOT pull `_install_devtools_formatters` (0 bytes in release/minimal builds).
  const unrelated = minimalShim([], shimSource, {
    direct: ['js_log_i32', 'bstr_in', 'alloc', 'dealloc', 'slice_from_parts'],
    module: true,
    minify: true,
  });
  assert.equal(unrelated.names.includes('_install_devtools_formatters'), false);
  assert.equal(unrelated.source.includes('devtoolsFormatters'), false);
  assert.equal(unrelated.source.includes('mires.devtools-formatter'), false);

  // Explicit extraction pulls ONLY `_install_devtools_formatters` with zero transitive dependencies.
  for (const opts of [
    { direct: ['_install_devtools_formatters'], module: false, minify: false },
    { direct: ['_install_devtools_formatters'], module: true, minify: false },
    { direct: ['_install_devtools_formatters'], module: true, minify: true },
  ]) {
    const extracted = minimalShim([], shimSource, opts);
    assert.deepEqual(extracted.names, ['_install_devtools_formatters']);
    parse(extracted.source, {
      ecmaVersion: 2018,
      sourceType: opts.module ? 'module' : 'script',
    });
  }
});

test('auto-installation is idempotent across multiple loads and preserves existing formatters', () => {
  const existing = { header: () => null, hasBody: () => false, body: () => null };
  const ctx = makeShimContext(shimSource, { devtoolsFormatters: [existing] });

  assert.equal(Array.isArray(ctx.devtoolsFormatters), true);
  assert.equal(ctx.devtoolsFormatters.length, 2);
  assert.equal(ctx.devtoolsFormatters[0], existing);

  const fmt = ctx.devtoolsFormatters[1];
  assert.equal(typeof fmt.header, 'function');
  assert.equal(typeof fmt.hasBody, 'function');
  assert.equal(typeof fmt.body, 'function');

  // Calling installer repeatedly returns the existing formatter without pushing duplicates.
  assert.equal(ctx.__rt._install_devtools_formatters(), fmt);
  assert.equal(ctx.devtoolsFormatters.length, 2);

  // Loading an independent second copy of the formatter snippet into the same realm is idempotent.
  const extracted = minimalShim([], shimSource, { direct: ['_install_devtools_formatters'] });
  vm.runInContext(extracted.source, ctx);
  assert.equal(ctx.devtoolsFormatters.length, 2);
  assert.equal(ctx.devtoolsFormatters[1], fmt);

  // Installing onto a custom target object works and is idempotent.
  const customTarget = {};
  const installed = ctx.__rt._install_devtools_formatters(customTarget);
  assert.equal(customTarget.devtoolsFormatters.length, 1);
  assert.equal(customTarget.devtoolsFormatters[0], installed);
  assert.equal(ctx.__rt._install_devtools_formatters(customTarget), installed);
  assert.equal(customTarget.devtoolsFormatters.length, 1);

  // Frozen / read-only `devtoolsFormatters` never throws.
  const frozenTarget = Object.freeze({ devtoolsFormatters: Object.freeze([]) });
  assert.doesNotThrow(() => ctx.__rt._install_devtools_formatters(frozenTarget));
});

test('formats fat slices: UTF-8 byte slices, binary bytes, typed arrays, object arrays, truncation, dangling', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];

  // 1. Valid UTF-8 Uint8Array slice with non-zero offset (including multi-byte emoji).
  const rawBytes = new TextEncoder().encode('XXhéllo 🦀YY');
  const utf8Slice = { $b: rawBytes, $o: 2, $l: rawBytes.length - 4 };
  const hUtf8 = fmt.header(utf8Slice);
  assert.ok(hUtf8);
  assert.equal(jsonmlText(hUtf8), '&[u8; 11] "héllo 🦀"');
  assert.equal(fmt.hasBody(utf8Slice), true);
  const bUtf8 = fmt.body(utf8Slice);
  const bUtf8Text = jsonmlText(bUtf8);
  assert.match(bUtf8Text, /len: 11/);
  assert.match(bUtf8Text, /offset: 2/);
  assert.match(bUtf8Text, /utf8: "héllo 🦀"/);
  assert.match(bUtf8Text, /\[0\]: 104/);

  // 2. Long UTF-8 Uint8Array slice (>80 chars) truncates cleanly with multi-byte boundary safety.
  const longUtf8 = new TextEncoder().encode('a'.repeat(79) + '🦀'.repeat(10));
  const longUtf8Slice = { $b: longUtf8, $o: 0, $l: longUtf8.length };
  const hLongUtf8 = jsonmlText(fmt.header(longUtf8Slice));
  assert.ok(hLongUtf8.startsWith(`&[u8; ${longUtf8.length}] "`));
  assert.ok(hLongUtf8.includes('...'), hLongUtf8);

  // 3. Invalid UTF-8 / binary Uint8Array slice renders raw bytes instead of broken UTF-8 text.
  const binSlice = { $b: new Uint8Array([0xff, 0xfe, 0x00, 0x01]), $o: 0, $l: 4 };
  const hBin = jsonmlText(fmt.header(binSlice));
  assert.equal(hBin, '&[u8; 4] [255, 254, 0, 1]');
  const bBinText = jsonmlText(fmt.body(binSlice));
  assert.equal(bBinText.includes('utf8:'), false);

  // 4. TypedArray slices (`Int32Array`, `Float64Array`).
  const i32Slice = { $b: new Int32Array([10, -20, 30]), $o: 0, $l: 3 };
  assert.equal(jsonmlText(fmt.header(i32Slice)), '&[i32; 3] [10, -20, 30]');
  const f64Slice = { $b: new Float64Array([1.5, -0]), $o: 0, $l: 2 };
  assert.equal(jsonmlText(fmt.header(f64Slice)), '&[f64; 2] [1.5, -0]');

  // 5. Generic JS Array slice of nested Mires enums.
  const objSlice = {
    $b: [{ TAG: 'Some', _0: 1 }, { TAG: 'None' }],
    $o: 0,
    $l: 2,
  };
  assert.equal(jsonmlText(fmt.header(objSlice)), '&[2] [Some(1), None]');
  const objBodyNodes = findObjectNodes(fmt.body(objSlice));
  assert.equal(objBodyNodes.length, 2);
  assert.equal(objBodyNodes[0].object, objSlice.$b[0]);
  assert.equal(objBodyNodes[1].object, objSlice.$b[1]);

  // 6. Large slice (> 64 elements) truncates body with `... (N more)`.
  const bigBuf = Array.from({ length: 100 }, (_, i) => i);
  const bigSlice = { $b: bigBuf, $o: 0, $l: 100 };
  assert.match(jsonmlText(fmt.header(bigSlice)), /^&\[100\] \[0, 1, 2, 3, 4, 5, \.\.\. \(94 more\)\]$/);
  const bigBodyText = jsonmlText(fmt.body(bigSlice));
  assert.match(bigBodyText, /\[63\]: 63/);
  assert.equal(bigBodyText.includes('[64]:'), false);
  assert.match(bigBodyText, /\.\.\. \(36 more\)/);

  // 7. Dangling numeric empty slice.
  const danglingSlice = { $b: 4, $o: 0, $l: 0 };
  assert.equal(jsonmlText(fmt.header(danglingSlice)), '&[0] (dangling)');
});

test('formats slots and pointers: basic, offset, field+$bo, scaled, window, dangling, poisoned', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];
  const rt = ctx.__rt;

  // 1. Basic slot pointing to primitive.
  const primSlot = { $b: [42], $o: 0 };
  assert.equal(jsonmlText(fmt.header(primSlot)), '&42');
  assert.equal(fmt.hasBody(primSlot), true);
  assert.match(jsonmlText(fmt.body(primSlot)), /pointee: 42.*offset: 0/);

  // 2. Offset slot pointing to nested object.
  const point = { x: 1, y: 2 };
  const offSlot = { $b: [null, point], $o: 1 };
  assert.equal(jsonmlText(fmt.header(offSlot)), '&{ x: 1, y: 2 } [+1]');
  const offObjs = findObjectNodes(fmt.body(offSlot));
  assert.equal(offObjs[0].object, point);

  // 3. Owned field slot with `$f` and `$bo`.
  const fieldSlot = { $b: { a: 1, b: 99 }, $o: 'b', $f: 1, $bo: 4 };
  assert.equal(jsonmlText(fmt.header(fieldSlot)), '&99');
  const fieldBody = jsonmlText(fmt.body(fieldSlot));
  assert.match(fieldBody, /pointee: 99/);
  assert.match(fieldBody, /offset: "b"/);
  assert.match(fieldBody, /byteOffset: 4/);
  assert.match(fieldBody, /ownedField: true/);

  // 4. Scaled byte-offset slot (`$s`).
  const scaled = { $b: [10, 20], $o: 4, $s: 4 };
  assert.equal(jsonmlText(fmt.header(scaled)), '*const u8 (byteOff=4, scale=4)');
  assert.match(jsonmlText(fmt.body(scaled)), /scale: 4/);

  // 5. Window slot (`$w`).
  const win = { $b: [1, 2, 3, 4], $o: 1, $w: 2 };
  assert.equal(jsonmlText(fmt.header(win)), '&[; 2] [2, 3]');
  assert.match(jsonmlText(fmt.body(win)), /window: 2/);

  // 6. Dangling slot from `__rt._dangling`.
  const dangling = rt._dangling(8);
  assert.equal(jsonmlText(fmt.header(dangling)), 'NonNull::dangling()');

  // 7. Provenance-less poisoned slot (`$b: undefined`).
  const poisoned = { $b: undefined, $o: NaN };
  assert.equal(jsonmlText(fmt.header(poisoned)), '*ptr (no provenance)');
});

test('formats fat dyn pointers and unsized-tail pointers', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];

  const data = { count: 7 };
  const dropFn = function drop_impl() {};
  const dynPtr = { $p: data, $m: [dropFn, 16, 8, () => {}, () => {}] };
  assert.equal(jsonmlText(fmt.header(dynPtr)), '&dyn Trait (size=16, align=8)');
  assert.equal(fmt.hasBody(dynPtr), true);
  const body = fmt.body(dynPtr);
  const bodyText = jsonmlText(body);
  assert.match(bodyText, /size: 16/);
  assert.match(bodyText, /align: 8/);
  assert.match(bodyText, /has_drop: true/);
  assert.match(bodyText, /methods: 2/);
  assert.equal(findObjectNodes(body)[0].object, data);

  const dynNoDrop = { $p: data, $m: [null, 4, 4] };
  assert.match(jsonmlText(fmt.body(dynNoDrop)), /has_drop: false/);

  const tailPtr = { $p: data, $m: 5 };
  assert.equal(jsonmlText(fmt.header(tailPtr)), '&<unsized> (tail_len=5)');
  assert.match(jsonmlText(fmt.body(tailPtr)), /tail_len: 5/);
});

test('formats ErrBox ($er) and tagged Rust enums (string tags, IntTag, unit, tuple, struct)', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];

  // 1. ErrBox (`function $er(e) { this._0 = e; }` and suffixed `$er$1`).
  const errVal = vm.runInContext(
    'function $er(e) { this._0 = e; } function $er$1(e) { this._0 = e; } [new $er("not found"), new $er$1({ code: 404 })]',
    ctx,
  );
  assert.equal(jsonmlText(fmt.header(errVal[0])), 'Err("not found")');
  assert.equal(fmt.hasBody(errVal[0]), true);
  assert.match(jsonmlText(fmt.body(errVal[0])), /_0: "not found"/);

  assert.equal(jsonmlText(fmt.header(errVal[1])), 'Err({ code: 404 })');
  assert.equal(findObjectNodes(fmt.body(errVal[1]))[0].object, errVal[1]._0);

  // 2. Unit enum variant (`None`, `Enum#0`): no expandable body.
  const none = { TAG: 'None' };
  assert.equal(jsonmlText(fmt.header(none)), 'None');
  assert.equal(fmt.hasBody(none), false);

  const intUnit = { TAG: 0 };
  assert.equal(jsonmlText(fmt.header(intUnit)), 'Enum#0');
  assert.equal(fmt.hasBody(intUnit), false);

  // 3. Tuple enum variants (`Some(42)`, `Pair(1, "x")`, `Enum#1(10)`).
  const some = { TAG: 'Some', _0: 42 };
  assert.equal(jsonmlText(fmt.header(some)), 'Some(42)');
  assert.equal(fmt.hasBody(some), true);
  const someBody = jsonmlText(fmt.body(some));
  assert.equal(someBody, '_0: 42');
  assert.equal(someBody.includes('TAG'), false);

  const pair = { TAG: 'Pair', _0: 1, _1: 'x' };
  assert.equal(jsonmlText(fmt.header(pair)), 'Pair(1, "x")');

  const intTuple = { TAG: 1, 0: 10 };
  assert.equal(jsonmlText(fmt.header(intTuple)), 'Enum#1(10)');
  assert.equal(jsonmlText(fmt.body(intTuple)), '0: 10');

  // 4. Struct enum variant (`Node { left, right }`) with nested enums.
  const node = {
    TAG: 'Node',
    left: { TAG: 'Some', _0: 1 },
    right: { TAG: 'None' },
  };
  assert.equal(jsonmlText(fmt.header(node)), 'Node { left: Some(1), right: None }');
  assert.equal(fmt.hasBody(node), true);
  const nodeBody = fmt.body(node);
  assert.equal(jsonmlText(nodeBody).includes('TAG'), false);
  const nodeChildren = findObjectNodes(nodeBody);
  assert.equal(nodeChildren.length, 2);
  assert.equal(nodeChildren[0].object, node.left);
  assert.equal(nodeChildren[1].object, node.right);
});

test('formats NativeVec, NativeString, dev std::vec::Vec, dev std::string::String, and HostBox', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];
  const rt = ctx.__rt;

  // 1. Array NativeVec (hides spare capacity slots beyond `len`).
  const arrVec = { buf: [10, 20, undefined, undefined], len: 2 };
  assert.equal(jsonmlText(fmt.header(arrVec)), 'Vec[2] [10, 20]');
  const arrVecBody = jsonmlText(fmt.body(arrVec));
  assert.match(arrVecBody, /len: 2/);
  assert.match(arrVecBody, /cap: 4/);
  assert.match(arrVecBody, /\[0\]: 10/);
  assert.match(arrVecBody, /\[1\]: 20/);
  assert.equal(arrVecBody.includes('[2]:'), false);

  // 2. TypedArray NativeVec (`Int32Array` & `Uint8Array` UTF-8).
  const i32Vec = { buf: new Int32Array([5, -3, 0, 0]), len: 2 };
  assert.equal(jsonmlText(fmt.header(i32Vec)), 'Vec<i32>[2] [5, -3]');

  const u8Utf8Vec = rt.nstr_into_nvec({ s: rt.bstr_in('hello 🦀'), cap: 16 });
  assert.equal(jsonmlText(fmt.header(u8Utf8Vec)), 'Vec<u8>[10] "hello 🦀"');
  assert.match(jsonmlText(fmt.body(u8Utf8Vec)), /utf8: "hello 🦀"/);

  // 3. NativeString (`{ s, cap }` with ASCII & UTF-8 byte-string decoding).
  const nstrAscii = { s: 'hello', cap: 16 };
  assert.equal(jsonmlText(fmt.header(nstrAscii)), 'String("hello")');
  assert.match(jsonmlText(fmt.body(nstrAscii)), /value: "hello".*len: 5.*cap: 16/);

  const nstrUtf8 = { s: rt.bstr_in('héllo 世界 🦀'), cap: 32 };
  assert.equal(jsonmlText(fmt.header(nstrUtf8)), 'String("héllo 世界 🦀")');
  assert.match(jsonmlText(fmt.body(nstrUtf8)), /value: "héllo 世界 🦀".*len: 18.*cap: 32/);

  // 4. Unoptimized dev `std::vec::Vec` & `std::string::String`.
  const stdVec = rt.nstr_into_vec({ s: rt.bstr_in('Rust 🦀'), cap: 16 });
  assert.equal(jsonmlText(fmt.header(stdVec)), 'Vec<u8>[9] "Rust 🦀"');
  assert.match(jsonmlText(fmt.body(stdVec)), /len: 9.*cap: 16/);

  const stdString = { vec: stdVec };
  assert.equal(jsonmlText(fmt.header(stdString)), 'String("Rust 🦀")');
  assert.match(jsonmlText(fmt.body(stdString)), /value: "Rust 🦀".*len: 9.*cap: 16/);

  const emptyStdString = { vec: rt.nstr_into_vec({ s: '', cap: 0 }) };
  assert.equal(jsonmlText(fmt.header(emptyStdString)), 'String("")');

  // 5. HostBox (`{ $v, $b, $d }`) across all borrow states.
  const hb = rt.box_new({ k: 1 }, () => {});
  assert.equal(jsonmlText(fmt.header(hb)), 'HostBox({ k: 1 }, borrows=0)');
  assert.match(jsonmlText(fmt.body(hb)), /borrows: 0.*has_drop: true/);

  rt.box_ref(hb, () => {
    assert.equal(jsonmlText(fmt.header(hb)), 'HostBox({ k: 1 }, borrows=1)');
  });
  rt.box_mut(hb, () => {
    assert.equal(jsonmlText(fmt.header(hb)), 'HostBox({ k: 1 }, borrows=mut)');
  });
  rt.box_drop(hb);
  assert.equal(jsonmlText(fmt.header(hb)), 'HostBox(<dropped>)');
  assert.match(jsonmlText(fmt.body(hb)), /value: <dropped>.*borrows: dropped.*has_drop: false/);
});

test('cycle safety and exception safety on cyclic graphs, proxies, and throwing getters', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];

  // 1. Self-referential enum graph (`Rc<RefCell<Node>>`-like cycle).
  const cyclicEnum = { TAG: 'Node' };
  cyclicEnum.next = cyclicEnum;
  assert.equal(jsonmlText(fmt.header(cyclicEnum)), 'Node { next: <circular> }');
  assert.equal(fmt.hasBody(cyclicEnum), true);

  // Programmatically walking `body` -> `config` terminates cleanly at MAX_CONFIG_DEPTH.
  let cfg;
  let steps = 0;
  while (fmt.hasBody(cyclicEnum, cfg) && steps < 100) {
    const b = fmt.body(cyclicEnum, cfg);
    const child = findObjectNodes(b)[0];
    assert.equal(child.object, cyclicEnum);
    cfg = child.config;
    steps += 1;
  }
  assert.equal(steps, 32);
  assert.equal(fmt.hasBody(cyclicEnum, cfg), false);
  assert.equal(fmt.body(cyclicEnum, cfg), null);

  // 2. Self-referential slot (`slot.$b[0] === slot`).
  const cyclicSlot = { $b: null, $o: 0 };
  cyclicSlot.$b = [cyclicSlot];
  assert.equal(jsonmlText(fmt.header(cyclicSlot)), '&<circular>');

  // 3. Mutual cycle between HostBox and NativeVec.
  const vec = { buf: [null], len: 1 };
  const box = { $v: vec, $b: 0, $d: undefined };
  vec.buf[0] = box;
  assert.equal(jsonmlText(fmt.header(box)), 'HostBox(Vec[1] [<circular>], borrows=0)');

  // 4. Throwing getter and hostile Proxy NEVER throw.
  const badGetter = {};
  Object.defineProperty(badGetter, 'TAG', {
    enumerable: true,
    get() {
      throw new Error('getter explosion');
    },
  });
  assert.equal(fmt.header(badGetter), null);
  assert.equal(fmt.hasBody(badGetter), false);
  assert.equal(fmt.body(badGetter), null);

  const hostileProxy = new Proxy(
    {},
    {
      getPrototypeOf() {
        throw new Error('proxy explosion');
      },
      ownKeys() {
        throw new Error('proxy keys explosion');
      },
    },
  );
  assert.equal(fmt.header(hostileProxy), null);
  assert.equal(fmt.hasBody(hostileProxy), false);
  assert.equal(fmt.body(hostileProxy), null);
});

test('never hijacks primitives, built-ins, plain JS objects, or near-miss user objects', () => {
  const ctx = makeShimContext();
  const fmt = ctx.devtoolsFormatters[0];

  class UserBox {
    constructor(v) {
      this._0 = v;
    }
  }

  const nonMires = [
    null,
    undefined,
    0,
    -0,
    42,
    NaN,
    Infinity,
    true,
    false,
    '',
    'hello',
    Symbol('sym'),
    BigInt(123),
    [],
    [1, 2, 3],
    new Uint8Array([1, 2, 3]),
    new Int32Array([1, 2]),
    new DataView(new ArrayBuffer(8)),
    new Date(),
    new Map([['a', 1]]),
    new Set([1, 2]),
    /abc/,
    new Error('err'),
    Promise.resolve(1),
    () => 1,
    {},
    Object.create(null),
    { a: 1, b: 2 },
    { name: 'Alice', age: 30 },
    // Near-misses
    { buf: 'not-an-array', len: 3 },
    { buf: [1, 2], len: 5 },
    { buf: [1, 2], len: -1 },
    { buf: [1, 2], len: 1, extra: true },
    { s: 'hi', cap: 1 },
    { s: 'snowman ☃', cap: 20 },
    { s: 'h\xe9llo', cap: 10 }, // invalid lone UTF-8 0xe9 byte
    { s: 'hi', cap: 10, extra: true },
    { TAG: '' },
    { TAG: null },
    { TAG: NaN },
    { TAG: { nested: 1 } },
    { $b: [1], $o: 0, userExtra: 1 },
    { $b: [1], $o: 0, $l: -1 },
    { $b: [1], $o: 0, $l: 1.5 },
    { $p: {}, $m: 'not-a-vtable' },
    { $p: {}, $m: [null, 4] },
    new UserBox(123),
  ];

  for (const val of nonMires) {
    assert.equal(fmt.header(val), null, `must not hijack ${Object.prototype.toString.call(val)}`);
    assert.equal(fmt.hasBody(val), false);
    assert.equal(fmt.body(val), null);
  }
});

test('prototype-pollution hardening (--polluted-proto)', () => {
  const ctx = vm.createContext({ TextEncoder, TextDecoder });
  vm.runInContext(
    `
    Object.prototype.devtoolsFormatters = ["polluted"];
    Object.prototype.TAG = "Poison";
    Object.prototype.$b = [999];
    Object.prototype.$o = 0;
    Object.prototype.$l = 1;
    Object.prototype.$v = "poison";
    Object.prototype.$d = null;
    Object.prototype.$p = {};
    Object.prototype.$m = [null, 4, 4];
    Object.prototype._0 = 999;
    Object.prototype.buf = [1, 2];
    Object.prototype.len = 1;
    Object.prototype.s = "poison";
    Object.prototype.cap = 10;
    Object.prototype.miresDepth = 999;
    Object.prototype.__mires_poison = 12345;
    `,
    ctx,
  );
  vm.runInContext(shimSource, ctx);

  // Own `devtoolsFormatters` array was created (polluted prototype property ignored).
  assert.equal(Object.prototype.hasOwnProperty.call(ctx, 'devtoolsFormatters'), true);
  assert.equal(ctx.devtoolsFormatters.length, 1);
  const fmt = ctx.devtoolsFormatters[0];

  // Plain empty object must NOT be hijacked despite all polluted prototype properties!
  const plain = vm.runInContext('({})', ctx);
  assert.equal(fmt.header(plain), null);
  assert.equal(fmt.hasBody(plain), false);

  // Real enum formats cleanly even when `Object.prototype.miresDepth = 999` and `Object.prototype.__mires_poison = 12345`.
  const realEnum = vm.runInContext('({ TAG: "Some", _0: 7 })', ctx);
  assert.equal(jsonmlText(fmt.header(realEnum, {})), 'Some(7)');
  assert.equal(jsonmlText(fmt.body(realEnum, {})), '_0: 7');

  // String-keyed slot must NOT read inherited polluted property from `Object.prototype`.
  const fieldSlot = vm.runInContext('({ $b: {}, $o: "__mires_poison" })', ctx);
  assert.equal(jsonmlText(fmt.header(fieldSlot)), '*ptr [off=__mires_poison]');
  assert.match(jsonmlText(fmt.body(fieldSlot)), /pointee: <unavailable>/);
});
