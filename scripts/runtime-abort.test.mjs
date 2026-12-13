import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { parse } from 'acorn';
import { minimalShim } from './test-runtime-shim.mjs';

const source = readFileSync(new URL('../runtime/shim.js', import.meta.url), 'utf8');
const direct = ['js_abort', 'abort_error', 'is_abort', 'prefix'];
const extracted = minimalShim([], source, { direct });
const errorOf = (f) => {
  try { f(); } catch (error) { return error; }
  assert.fail('expected a throw');
};

function verify(rt) {
  const abort = errorOf(() => rt.js_abort('panic'));
  assert.equal(abort.message, 'rust abort: panic');
  assert.equal(abort.name, 'Error');
  assert.equal(rt.is_abort(abort), true);
  assert.deepEqual(Reflect.ownKeys(abort).sort(), ['message', 'stack']);
  assert.equal(Object.getPrototypeOf(abort).constructor.name, 'Error');
  const proxy = Proxy.revocable({}, {}); proxy.revoke();
  const foreign = vm.runInNewContext('new Error("foreign")');
  for (const value of [undefined, null, false, 0, -0, NaN, 'error', Symbol('error'), {},
    new Error('rust abort: panic'), new RangeError('range'), proxy.proxy, foreign]) {
    assert.equal(rt.is_abort(value), false);
    let conversions = 0;
    const thrown = errorOf(() => rt.js_abort({[Symbol.toPrimitive]() { conversions++; throw value; }}));
    assert.ok(Object.is(thrown, value));
    assert.equal(conversions, 1);
    assert.equal(rt.is_abort(thrown), false);
  }
  const observed = new Proxy({}, {get() { assert.fail('classification read a host property'); }});
  assert.equal(rt.is_abort(observed), false);
  let conversions = 0;
  const converted = errorOf(() => rt.js_abort({[Symbol.toPrimitive](hint) {
    assert.equal(hint, 'default'); conversions++; return 'converted';
  }}));
  assert.equal(conversions, 1);
  assert.equal(converted.message, 'rust abort: converted');
  assert.equal(rt.is_abort(converted), true);
  const trap = new Error('trap');
  const descriptors = Object.getOwnPropertyDescriptors(trap);
  assert.equal(rt.abort_error(trap), trap);
  assert.deepEqual(Object.getOwnPropertyDescriptors(trap), descriptors);
  assert.equal(rt.is_abort(trap), true);
  for (const prim of ['boom', null, undefined, 42, false, Symbol('s')]) {
    const wrapped = rt.abort_error(prim);
    assert.ok(wrapped instanceof Error || Object.getPrototypeOf(wrapped).constructor.name === 'Error');
    assert.equal(wrapped.message, String(prim));
    assert.equal(rt.is_abort(wrapped), true);
  }
  for (const run of [() => rt.prefix(null, 0, 0)]) {
    assert.equal(rt.is_abort(errorOf(run)), true);
  }
  return abort;
}

for (const [name, text] of [['full', source], ['extracted', extracted.source]]) {
  test(`${name}: abort identity, host values, conversions and explicit runtime traps`, () => {
    parse(text, {ecmaVersion: 2018});
    const context = vm.createContext({ TextEncoder, TextDecoder });
    vm.runInContext(text, context);
    verify(context.__rt);
  });
  test(`${name}: separately instantiated local runtimes share abort identities`, () => {
    const context = vm.createContext({ TextEncoder, TextDecoder });
    const local = text.replaceAll('globalThis.__rt', '__rt');
    vm.runInContext(`globalThis.make = () => { let __rt; ${local}; return __rt; };`, context);
    const first = context.make(), second = context.make();
    const abort = verify(first);
    assert.notEqual(first, second);
    assert.equal(second.is_abort(abort), true);
    assert.equal(first.is_abort(errorOf(() => second.js_abort('other'))), true);
  });
  test(`${name}: runtime reload in a fresh lexical scope keeps prior abort identities`, () => {
    const context = vm.createContext({ TextEncoder, TextDecoder });
    vm.runInContext(`{ ${text} }`, context);
    const abort = verify(context.__rt);
    vm.runInContext(`{ ${text} }`, context);
    assert.equal(context.__rt.is_abort(abort), true);
  });
}

test('extraction retains abort dependencies and omits them for an unrelated helper', () => {
  for (const name of ['_abort_errors', 'abort_error', 'is_abort']) assert.ok(extracted.names.includes(name));
  const log = minimalShim([], source, {direct: ['js_log_i32']});
  assert.deepEqual(log.names, ['js_log_i32']);
});

test('unregistered-abort mutation rejects', () => {
  const mutant = source.replace('throw __rt.abort_error(new Error("rust abort: " + msg));',
    'throw new Error("rust abort: " + msg);');
  assert.notEqual(mutant, source);
  const context = vm.createContext({ TextEncoder, TextDecoder }); vm.runInContext(mutant, context);
  assert.throws(() => verify(context.__rt), assert.AssertionError);
});

test('separate ESM runtime instances share the same abort registry', async () => {
  const module = minimalShim([], source, {direct, module: true}).source
    .replaceAll('globalThis.__rt', '__rt');
  const load = (name) => import('data:text/javascript;base64,' +
    Buffer.from(`let __rt; ${module}\n// ${name}`).toString('base64'));
  const first = await load('first'), second = await load('second');
  assert.notEqual(first.js_abort, second.js_abort);
  const abort = verify(first);
  assert.equal(second.is_abort(abort), true);
  assert.equal(first.is_abort(errorOf(() => second.js_abort('other'))), true);
});

test('is_abort detects JS engine stack overflows without misclassifying ordinary RangeErrors or running Drops', () => {
  const ctx = vm.createContext({ TextEncoder, TextDecoder });
  vm.runInContext(source, ctx);
  const rt = ctx.__rt;

  const CtxRangeError = vm.runInContext('RangeError', ctx);
  const CtxError = vm.runInContext('Error', ctx);

  // V8, JSC/Bun (trailing period), and SpiderMonkey stack-overflow RangeErrors.
  assert.equal(rt.is_abort(new CtxRangeError('Maximum call stack size exceeded')), true);
  assert.equal(rt.is_abort(new CtxRangeError('Maximum call stack size exceeded.')), true);
  assert.equal(rt.is_abort(new CtxRangeError('too much recursion')), true);

  // Non-stack RangeErrors must NOT be misclassified as aborts.
  assert.equal(rt.is_abort(new CtxRangeError('Invalid array length')), false);
  assert.equal(rt.is_abort(new CtxRangeError('Invalid typed array length: -1')), false);
  assert.equal(rt.is_abort(new CtxRangeError('toFixed() digits argument must be between 0 and 100')), false);
  assert.equal(rt.is_abort(new CtxError('Maximum call stack size exceeded')), false);

  // Subclass of RangeError or getter-based message cannot spoof a native stack-overflow RangeError.
  class SubRangeError extends CtxRangeError {}
  assert.equal(rt.is_abort(new SubRangeError('Maximum call stack size exceeded')), false);
  const getterErr = new CtxRangeError('other');
  let getterRan = false;
  Object.defineProperty(getterErr, 'message', {
    get() {
      getterRan = true;
      return 'Maximum call stack size exceeded';
    },
    configurable: true,
  });
  assert.equal(rt.is_abort(getterErr), false);
  assert.equal(getterRan, false);

  // Real JS recursion stack overflow across unwinding frames must never be caught by `js_catch_unwind`
  // and must never run cleanup `Drop` handlers even at the exact stack-exhaustion boundary.
  const result = vm.runInContext(
    `(() => {
      let maxDrops = 0;
      for (let pad = 0; pad < 24; pad++) {
        let drops = 0;
        let caughtByCatchUnwind = false;
        const recurse = (n) => {
          try {
            return recurse(n + 1) + 1;
          } catch (e) {
            if (__rt.is_abort(e)) throw e;
            drops++;
            throw e;
          }
        };
        const padCall = (k) => (k > 0 ? padCall(k - 1) + 1 : recurse(0));
        try {
          const r = __rt.js_catch_unwind(() => padCall(pad), 0);
          if (!r.ok) caughtByCatchUnwind = true;
        } catch (e) {
          if (!__rt.is_abort(e)) throw new Error('expected stack overflow to satisfy is_abort');
        }
        if (caughtByCatchUnwind) throw new Error('js_catch_unwind must rethrow stack overflow');
        if (drops > maxDrops) maxDrops = drops;
      }
      return maxDrops;
    })()`,
    ctx,
  );
  assert.equal(result, 0);
});
