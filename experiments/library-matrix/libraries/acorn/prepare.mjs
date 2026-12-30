// The ports omit Acorn's stack overflow wrapper. Inline its two callbacks in
// this secondary control only. Re-review both edits on any upstream change.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'

const source = readFileSync(new URL('../../node_modules/acorn/dist/acorn.mjs', import.meta.url), 'utf8')
const sha256 = text => createHash('sha256').update(text).digest('hex')
assert.equal(sha256(source), '7ae995d30aa3613cc5a97642bd65b6fe9416aca8c1f4d2f66bd73b1376360040')

const code = source
  .replace('    var this$1$1 = this;\n\n  var node = this.options.program', '  var node = this.options.program')
  .replace('return this.catchStackOverflow(function () { return this$1$1.parseTopLevel(node); })',
    'return this.parseTopLevel(node)')
  .replace(/\n\npp\$9\.catchStackOverflow = function\(f\) \{[\s\S]*?\n\};/, '')
  .replace(/  var this\$1\$1 = this;\n\n  return this\.catchStackOverflow\(function \(\) \{\n([\s\S]*?)\n  \}\)/,
    (_, body) => body.replaceAll('this$1$1', 'this').replace(/^  /gm, ''))
assert.equal(sha256(code), '6be9ae8720af578d59d2a02597190243da76d14daf00576350aed70985b89bfc')
const dir = new URL('restricted/', import.meta.url)
mkdirSync(dir, { recursive: true })
writeFileSync(new URL('acorn.mjs', dir), code)
