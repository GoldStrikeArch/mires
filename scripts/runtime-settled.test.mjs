import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import vm from 'node:vm'
import { minimalShim } from './test-runtime-shim.mjs'

function runtime(source) {
  const jobs = [], context = vm.createContext({ queueMicrotask: callback => jobs.push(callback) })
  vm.runInContext(source, context)
  return { settled: context.__rt.settled, drain: () => { while (jobs.length) jobs.shift()() } }
}

function getterContract(rt) {
  const trace = [], result = [], token = {}
  const method = new Proxy(function () {}, {
    get() { throw new Error('must not read the callable call property') },
    apply(target, receiver, args) {
      assert.equal(receiver, thenable)
      trace.push('apply')
      args[0](token)
    },
  })
  const thenable = Object.create({
    get then() {
      trace.push('get')
      assert.equal(trace.length, 1, 'then getter must run once')
      assert.equal(this, thenable)
      return method
    },
  })
  rt.settled(thenable, (value, ok) => { trace.push('callback'); result.push([value, ok]) })
  assert.deepEqual(trace, ['get', 'apply', 'callback'])
  assert.deepEqual(result, [[token, true]])
}

// The historical harness compared two sibling repositories. Exercise this standalone runtime.
for (const compiler of ['mires-v2']) {
  const source = await readFile(new URL('../runtime/shim.js', import.meta.url), 'utf8')
  test(`${compiler}: then lookup executes once with its original receiver`, () => getterContract(runtime(source)))
  test(`${compiler}: the extracted runtime preserves the getter contract`, () => {
    const extracted = minimalShim(['__rt.settled(value, callback)'], source)
    assert.deepEqual(extracted.names, ['settled'])
    getterContract(runtime(extracted.source))
  })
  test(`${compiler}: nullish/non-callable values remain deferred and errors retain identity`, () => {
    const rt = runtime(source), result = [], value = { then: 42 }
    for (const input of [null, undefined, 7, 'plain', value]) rt.settled(input, (x, ok) => result.push([x, ok]))
    assert.equal(result.length, 0)
    rt.drain()
    assert.deepEqual(result, [[null, true], [undefined, true], [7, true], ['plain', true], [value, true]])
    const token = {}
    assert.throws(() => rt.settled({ get then() { throw token } }, () => {}), error => error === token)
    assert.throws(() => rt.settled({ then() { throw token } }, () => {}), error => error === token)
    assert.throws(() => rt.settled({ then(resolve) { resolve(1) } }, () => { throw token }), error => error === token)
    rt.settled({ then(resolve, reject) { reject(token) } }, (x, ok) => result.push([x, ok]))
    assert.deepEqual(result.at(-1), [token, false])
  })
  test(`${compiler}: the original double-lookup implementation fails the contract`, () => {
    const broken = source.replace(
      'const then = value !== null && value !== undefined ? value.then : undefined;',
      'const then = value !== null && value !== undefined ? value.then : undefined; if (typeof then === "function") value.then;',
    )
    assert.notEqual(broken, source)
    assert.throws(() => getterContract(runtime(broken)), /then getter must run once/)
  })
  test(`${compiler}: cb_replace stabilizes callback identity and resists Object.prototype.$f pollution`, () => {
    const extracted = minimalShim(['__rt.cb_replace(fn, prev)'], source)
    assert.deepEqual(extracted.names, ['cb_replace'])
    const context = vm.createContext({})
    vm.runInContext(extracted.source, context)
    const { cb_replace } = context.__rt

    const sentinel = Symbol.for('react.memo_cache_sentinel')
    const w1 = cb_replace((a, b) => a + b, sentinel)
    assert.equal(typeof w1, 'function')
    assert.equal(w1(2, 3), 5)

    const w2 = cb_replace((a, b) => a * b, w1)
    assert.strictEqual(w2, w1)
    assert.equal(w1(2, 3), 6)

    // Polluting Object.prototype.$f must not trick cb_replace into mutating an unrelated function.
    const plain = (x) => x + 10
    vm.runInContext('Object.prototype.$f = () => -1;', context)
    try {
      const w3 = cb_replace((x) => x + 20, plain)
      assert.notStrictEqual(w3, plain)
      assert.equal(w3(5), 25)
      assert.equal(plain(5), 15)
    } finally {
      vm.runInContext('delete Object.prototype.$f;', context)
    }
  })
}
