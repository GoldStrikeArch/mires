import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';
import { parse } from 'acorn';
import { minimalShim } from './test-runtime-shim.mjs';

const shimSource = fs.readFileSync(new URL('../runtime/shim.js', import.meta.url), 'utf8');
const providerSource = fs.readFileSync(
  new URL('../cargo-mires/src/rofs_provider.js', import.meta.url),
  'utf8',
);

const { createRoFs, ROFS_ERR } = new Function(
  `${providerSource}\nreturn { createRoFs, ROFS_ERR };`,
)();

const OP_READ_FILE = 0;
const OP_STAT = 1;
const OP_LSTAT = 2;
const OP_READ_DIR = 3;
const OP_CANONICALIZE = 4;
const OP_CWD = 5;
const OP_ENV_VAR = 6;

function createFixtureTree() {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'mires-rofs-test-'));
  const root = path.join(base, 'pkg');
  const secondary = path.join(base, 'registry');
  const evilSibling = path.join(base, 'pkg-evil');
  const outside = path.join(base, 'outside');

  fs.mkdirSync(path.join(root, 'sub', 'nested'), { recursive: true });
  fs.mkdirSync(path.join(secondary, 'fixtures'), { recursive: true });
  fs.mkdirSync(evilSibling, { recursive: true });
  fs.mkdirSync(outside, { recursive: true });

  fs.writeFileSync(path.join(root, 'hello.txt'), 'hello, mires!\n', 'utf8');
  fs.writeFileSync(path.join(root, 'empty.bin'), Buffer.alloc(0));
  const allBytes = Uint8Array.from({ length: 256 }, (_, i) => i);
  fs.writeFileSync(path.join(root, 'sub', 'bytes.bin'), allBytes);
  fs.writeFileSync(path.join(root, 'sub', 'nested', 'utf8.txt'), 'héllo 世界 🦀', 'utf8');
  // Edge case: a filename literally starting with `..` inside the root must be allowed.
  fs.writeFileSync(path.join(root, '..dotfile'), 'inside-dots', 'utf8');
  fs.writeFileSync(path.join(secondary, 'fixtures', 'shared.json'), '{"ok":true}', 'utf8');
  fs.writeFileSync(path.join(evilSibling, 'secret.txt'), 'evil-sibling-secret', 'utf8');
  fs.writeFileSync(path.join(outside, 'secret.txt'), 'top-secret', 'utf8');

  // Symlinks:
  // 1) linked-allowed -> secondary/fixtures (allowed when secondary is also mounted)
  // 2) linked-escape -> outside/secret.txt (always rejected!)
  // 3) linked-escape-dir -> outside (always rejected, even for missing children!)
  // 4) linked-dangling-escape -> outside/does-not-exist.txt (always rejected!)
  fs.symlinkSync(path.join(secondary, 'fixtures'), path.join(root, 'linked-allowed'));
  fs.symlinkSync(path.join(outside, 'secret.txt'), path.join(root, 'linked-escape'));
  fs.symlinkSync(path.join(outside), path.join(root, 'linked-escape-dir'));
  fs.symlinkSync(
    path.join(outside, 'does-not-exist.txt'),
    path.join(root, 'linked-dangling-escape'),
  );

  return {
    base,
    root,
    secondary,
    evilSibling,
    outside,
    allBytes,
    cleanup() {
      fs.rmSync(base, { recursive: true, force: true });
    },
  };
}

function makeShimContext(source, extraGlobals = {}) {
  const ctx = vm.createContext({
    TextEncoder,
    TextDecoder,
    ...extraGlobals,
  });
  vm.runInContext(source, ctx);
  return ctx;
}

function callRofsBytes(rt, op, arg, targetKind = 'u8') {
  const len = rt.js_rofs_op(op, arg);
  if (len < 0) return { err: len };
  if (len === 0) return { bytes: new Uint8Array(0) };
  if (targetKind === 'u8') {
    const buf = new Uint8Array(len);
    const rc = rt.js_rofs_take({ $b: buf, $o: 0 }, len);
    assert.equal(rc, 0);
    return { bytes: buf };
  }
  if (targetKind === 'offset_u8') {
    const buf = new Uint8Array(len + 8);
    buf.fill(0xaa);
    const rc = rt.js_rofs_take({ $b: buf, $o: 4 }, len);
    assert.equal(rc, 0);
    assert.equal(buf[3], 0xaa);
    assert.equal(buf[len + 4], 0xaa);
    return { bytes: buf.slice(4, 4 + len) };
  }
  if (targetKind === 'dataview') {
    const ab = new ArrayBuffer(len);
    const dv = new DataView(ab);
    const rc = rt.js_rofs_take({ $b: dv, $o: 0 }, len);
    assert.equal(rc, 0);
    return { bytes: new Uint8Array(ab) };
  }
  if (targetKind === 'array') {
    const arr = new Array(len).fill(0);
    const rc = rt.js_rofs_take({ $b: arr, $o: 0 }, len);
    assert.equal(rc, 0);
    return { bytes: Uint8Array.from(arr) };
  }
  throw new Error(`unknown targetKind ${targetKind}`);
}

function decodeStat(bytes) {
  assert.equal(bytes.length, 12);
  const flags = bytes[0];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const lo = dv.getUint32(4, true);
  const hi = dv.getUint32(8, true);
  return {
    isFile: (flags & 1) !== 0,
    isDir: (flags & 2) !== 0,
    isSymlink: (flags & 4) !== 0,
    len: hi * 4294967296 + lo,
  };
}

function decodeReadDir(bytes) {
  const entries = [];
  const dec = new TextDecoder('utf-8');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = 0;
  while (pos < bytes.length) {
    const flags = bytes[pos];
    const nameLen = dv.getUint32(pos + 1, true);
    pos += 5;
    const name = dec.decode(bytes.subarray(pos, pos + nameLen));
    pos += nameLen;
    entries.push({
      name,
      isFile: (flags & 1) !== 0,
      isDir: (flags & 2) !== 0,
      isSymlink: (flags & 4) !== 0,
    });
  }
  return entries;
}

test('ES2018 syntax and minimal-shim tree-shaking for js_rofs_op / js_rofs_take', () => {
  parse(shimSource, { ecmaVersion: 2018 });
  const extracted = minimalShim([], shimSource, { direct: ['js_rofs_op', 'js_rofs_take'] });
  parse(extracted.source, { ecmaVersion: 2018 });
  assert.ok(extracted.names.includes('js_rofs_op'));
  assert.ok(extracted.names.includes('js_rofs_take'));

  // Unrelated programs must never pull in js_rofs_op or js_rofs_take.
  const unrelated = minimalShim([], shimSource, { direct: ['js_log_i32'] });
  assert.equal(unrelated.names.includes('js_rofs_op'), false);
  assert.equal(unrelated.names.includes('js_rofs_take'), false);
});

test('unmounted fallback returns Unsupported (-1) for all FS ops and NotFound (-2) for env', () => {
  const extracted = minimalShim([], shimSource, { direct: ['js_rofs_op', 'js_rofs_take'] });
  for (const text of [shimSource, extracted.source]) {
    const ctx = makeShimContext(text);
    const rt = ctx.__rt;
    assert.equal(rt.js_rofs_op(OP_READ_FILE, 'hello.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rt.js_rofs_op(OP_STAT, 'hello.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rt.js_rofs_op(OP_LSTAT, 'hello.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rt.js_rofs_op(OP_READ_DIR, '.'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rt.js_rofs_op(OP_CANONICALIZE, 'hello.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rt.js_rofs_op(OP_CWD, ''), ROFS_ERR.UNSUPPORTED);
    assert.equal(rt.js_rofs_op(OP_ENV_VAR, 'CARGO_MANIFEST_DIR'), ROFS_ERR.NOT_FOUND);
    assert.equal(rt.js_rofs_take({ $b: new Uint8Array(4), $o: 0 }, 4), ROFS_ERR.INVALID_INPUT);
  }
});

test('mounted ROFS reads files, metadata, dirs, canonicalize, cwd, and env across all buffer kinds', () => {
  const fx = createFixtureTree();
  try {
    const env = {
      CARGO_MANIFEST_DIR: fx.root,
      PROPTEST_CASES: '32',
    };
    const rofs = createRoFs(fs, path, [fx.root, fx.secondary], env);
    assert.equal(Object.isFrozen(rofs), true);

    const extracted = minimalShim([], shimSource, { direct: ['js_rofs_op', 'js_rofs_take'] });
    for (const text of [shimSource, extracted.source]) {
      const ctx = makeShimContext(text, {
        __mires_rofs: rofs,
        __mires_test_env: Object.freeze(Object.assign(Object.create(null), env)),
      });
      const rt = ctx.__rt;

      // Read UTF-8 text file across Uint8Array, offset Uint8Array, DataView, and plain Array slots.
      for (const kind of ['u8', 'offset_u8', 'dataview', 'array']) {
        const res = callRofsBytes(rt, OP_READ_FILE, 'hello.txt', kind);
        assert.equal(new TextDecoder().decode(res.bytes), 'hello, mires!\n');
      }

      // Empty file succeeds with 0 bytes.
      const emptyRes = callRofsBytes(rt, OP_READ_FILE, 'empty.bin');
      assert.equal(emptyRes.bytes.length, 0);

      // Arbitrary binary bytes 0x00..0xff survive lossless transfer.
      const binRes = callRofsBytes(rt, OP_READ_FILE, 'sub/bytes.bin');
      assert.deepEqual(binRes.bytes, fx.allBytes);

      // Nested UTF-8 content.
      const utf8Res = callRofsBytes(rt, OP_READ_FILE, './sub/nested/utf8.txt');
      assert.equal(new TextDecoder().decode(utf8Res.bytes), 'héllo 世界 🦀');

      // File literally named `..dotfile` inside root is NOT falsely rejected as `..` escape.
      const dotRes = callRofsBytes(rt, OP_READ_FILE, '..dotfile');
      assert.equal(new TextDecoder().decode(dotRes.bytes), 'inside-dots');

      // Symlink to second explicitly allowed root works.
      const linkedRes = callRofsBytes(rt, OP_READ_FILE, 'linked-allowed/shared.json');
      assert.equal(new TextDecoder().decode(linkedRes.bytes), '{"ok":true}');

      // Missing file inside root returns NotFound (-2).
      assert.equal(rt.js_rofs_op(OP_READ_FILE, 'missing.txt'), ROFS_ERR.NOT_FOUND);
      assert.equal(rt.js_rofs_op(OP_STAT, 'sub/missing.txt'), ROFS_ERR.NOT_FOUND);

      // Reading a directory as a file returns IsADirectory (-5).
      assert.equal(rt.js_rofs_op(OP_READ_FILE, 'sub'), ROFS_ERR.IS_A_DIRECTORY);

      // stat & lstat on files, directories, and symlinks.
      const fileStat = decodeStat(callRofsBytes(rt, OP_STAT, 'sub/bytes.bin').bytes);
      assert.deepEqual(fileStat, { isFile: true, isDir: false, isSymlink: false, len: 256 });
      const dirStat = decodeStat(callRofsBytes(rt, OP_STAT, 'sub').bytes);
      assert.equal(dirStat.isDir, true);
      assert.equal(dirStat.isFile, false);
      const linkLstat = decodeStat(callRofsBytes(rt, OP_LSTAT, 'linked-allowed').bytes);
      assert.equal(linkLstat.isSymlink, true);

      // readDir returns deterministic sorted entries; readDir on regular file returns NotADirectory (-4).
      const entries = decodeReadDir(callRofsBytes(rt, OP_READ_DIR, 'sub').bytes);
      assert.deepEqual(
        entries.map((e) => [e.name, e.isFile, e.isDir]),
        [
          ['bytes.bin', true, false],
          ['nested', false, true],
        ],
      );
      assert.equal(rt.js_rofs_op(OP_READ_DIR, 'hello.txt'), ROFS_ERR.NOT_A_DIRECTORY);

      // canonicalize resolves relative paths into canonical virtual paths.
      const canon = new TextDecoder().decode(
        callRofsBytes(rt, OP_CANONICALIZE, './sub/../hello.txt').bytes,
      );
      assert.equal(canon, fs.realpathSync(path.join(fx.root, 'hello.txt')));

      // cwd returns mounted primary root.
      const cwd = new TextDecoder().decode(callRofsBytes(rt, OP_CWD, '').bytes);
      assert.equal(cwd, rofs.root);

      // envVar reads allowed test env vars and misses unknown keys.
      const manifestDir = new TextDecoder().decode(
        callRofsBytes(rt, OP_ENV_VAR, 'CARGO_MANIFEST_DIR').bytes,
      );
      assert.equal(manifestDir, fx.root);
      assert.equal(rt.js_rofs_op(OP_ENV_VAR, 'NOT_SET_VAR'), ROFS_ERR.NOT_FOUND);
    }
  } finally {
    fx.cleanup();
  }
});

test('strict containment rejects .. traversal, sibling-prefix, escaping symlinks, NUL bytes, and all writes', () => {
  const fx = createFixtureTree();
  try {
    const rofs = createRoFs(fs, path, [fx.root], null);
    const ctx = makeShimContext(shimSource, { __mires_rofs: rofs });
    const rt = ctx.__rt;

    // 1) Relative `..` escapes.
    for (const badPath of [
      '../outside/secret.txt',
      'sub/../../outside/secret.txt',
      '../pkg-evil/secret.txt',
      path.join(fx.outside, 'secret.txt'),
      path.join(fx.evilSibling, 'secret.txt'),
    ]) {
      assert.equal(rt.js_rofs_op(OP_READ_FILE, badPath), ROFS_ERR.PERMISSION_DENIED, badPath);
      assert.equal(rt.js_rofs_op(OP_STAT, badPath), ROFS_ERR.PERMISSION_DENIED, badPath);
      assert.equal(rt.js_rofs_op(OP_READ_DIR, badPath), ROFS_ERR.PERMISSION_DENIED, badPath);
      assert.equal(rt.js_rofs_op(OP_CANONICALIZE, badPath), ROFS_ERR.PERMISSION_DENIED, badPath);
    }

    // 2) Escaping symlinks (file, dir, missing child through escaping dir, dangling escaping symlink,
    //    and symlink to secondary root when secondary is NOT mounted).
    for (const badLink of [
      'linked-escape',
      'linked-escape-dir/secret.txt',
      'linked-escape-dir/nonexistent.txt',
      'linked-dangling-escape',
      'linked-allowed/shared.json',
    ]) {
      assert.equal(rt.js_rofs_op(OP_READ_FILE, badLink), ROFS_ERR.PERMISSION_DENIED, badLink);
      assert.equal(rt.js_rofs_op(OP_STAT, badLink), ROFS_ERR.PERMISSION_DENIED, badLink);
      assert.equal(rt.js_rofs_op(OP_CANONICALIZE, badLink), ROFS_ERR.PERMISSION_DENIED, badLink);
    }

    // 3) Invalid paths (empty string, NUL byte).
    assert.equal(rt.js_rofs_op(OP_READ_FILE, ''), ROFS_ERR.INVALID_INPUT);
    assert.equal(rt.js_rofs_op(OP_READ_FILE, 'hello\0.txt'), ROFS_ERR.INVALID_INPUT);

    // 4) Strictly read-only: every mutating operation refuses with UNSUPPORTED and leaves disk untouched.
    assert.equal(rofs.writeFile('new.txt', new Uint8Array([1])), ROFS_ERR.UNSUPPORTED);
    assert.equal(rofs.mkdir('newdir'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rofs.rm('hello.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rofs.rename('hello.txt', 'moved.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(rofs.unlink('hello.txt'), ROFS_ERR.UNSUPPORTED);
    assert.equal(fs.existsSync(path.join(fx.root, 'new.txt')), false);
    assert.equal(fs.existsSync(path.join(fx.root, 'newdir')), false);
    assert.equal(fs.existsSync(path.join(fx.root, 'hello.txt')), true);
  } finally {
    fx.cleanup();
  }
});

test('polluted Object.prototype does not leak into envVar or stat/readDir flags', () => {
  const ctx = makeShimContext(shimSource, {
    __mires_test_env: { KNOWN: 'yes' },
    __mires_rofs: {
      stat: () => ({ isFile: true, len: 7 }),
      readDir: () => [{ name: 'a.txt', isFile: true }],
    },
  });
  vm.runInContext(
    `
    Object.prototype.LEAKED_ENV = "polluted";
    Object.prototype.isDir = true;
    Object.prototype.isSymlink = true;
    `,
    ctx,
  );
  const rt = ctx.__rt;
  assert.equal(rt.js_rofs_op(OP_ENV_VAR, 'LEAKED_ENV'), ROFS_ERR.NOT_FOUND);
  const known = new TextDecoder().decode(callRofsBytes(rt, OP_ENV_VAR, 'KNOWN').bytes);
  assert.equal(known, 'yes');

  const st = decodeStat(callRofsBytes(rt, OP_STAT, 'a.txt').bytes);
  assert.deepEqual(st, { isFile: true, isDir: false, isSymlink: false, len: 7 });

  const dir = decodeReadDir(callRofsBytes(rt, OP_READ_DIR, '.').bytes);
  assert.deepEqual(dir, [{ name: 'a.txt', isFile: true, isDir: false, isSymlink: false }]);
});
