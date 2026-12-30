// Standalone compiler diagnostics. The regular matrix builds the equivalent
// application code using the workarounds described in the port notes.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { buildMires } from '../../languages/rust/compile.mjs'
import { repositoryRoot } from '../../tools/lib/registry.mjs'

const checks = {
  values({ collectNum }) {
    assert.equal(collectNum(42), 42)
  },
  snapshot({ make, read }) {
    for (const text of ['a', 'ö', 'п', '切', '🪐']) assert.equal(read(make(text))(), text)
  },
}
for (const [id, check] of Object.entries(checks)) {
  const { program } = buildMires({
    name: 'repro_' + id,
    entry: fileURLToPath(new URL(id + '.rs', import.meta.url)),
    dir: resolve(repositoryRoot, 'build/library-matrix/mires-bug-repros', id),
  })
  const module = await import(pathToFileURL(program))
  try {
    check(module)
    console.log(id, 'passed')
  } catch (error) {
    console.error(id, error.message)
    process.exitCode = 1
  }
}
