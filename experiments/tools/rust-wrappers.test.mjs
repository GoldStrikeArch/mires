import assert from 'node:assert/strict'
import { test } from 'node:test'
import { rustWrappers } from './rust-wrappers.mjs'

const manifest = tuples => `const PACKAGE_EXPORTS: &[(&str, &str, u8, i8, &str)] = &[
  ${tuples}
];`

test('named wrappers preserve aliases, argument forwarding and function length', async () => {
  const { code, names } = rustWrappers(manifest(`
    ("transform", "rust_transform", 2, 1, "transformValue"),
    ("reset", "rustReset", 0, -1, "reset"),
  `), ['support_code'])
  assert.deepEqual(names, ['transform', 'reset'])
  const program = `
    export const rustTransform = (...args) => args
    export const rustReset = () => true
    export const supportCode = 42
  `
  const url = source => 'data:text/javascript;base64,' + Buffer.from(source).toString('base64')
  const source = code.replace('./program.js', url(program))
  const api = await import(url(`${source}\nexport { ${names.join(', ')}, support_code }`))
  assert.equal(api.transform.name, 'transformValue')
  assert.equal(api.transform.length, 1)
  assert.deepEqual(api.transform(1, 2), [1, 2])
  assert.deepEqual(api.transform(1), [1, undefined])
  assert.equal(api.reset(), true)
  assert.equal(api.support_code, 42)
})

test('invalid signatures cannot silently truncate a wrapper', () => {
  for (const [arity, defaultAt] of [[5, -1], [1, -2], [1, 1]]) {
    const tuple = `("load", "rust_load", ${arity}, ${defaultAt}, "load"),`
    assert.throws(() => rustWrappers(manifest(tuple)), /Invalid wrapper signature/)
  }
  assert.throws(() => rustWrappers(manifest('').slice(0, -2)), /Unterminated/)
})
