// Zod installs its default memoizer when the configured value is falsy. Supply
// the public hooks so the interpreted parser still allocates each fresh output
// but never checks an identity table. This control is for JSON trees only.
import { config } from '../../node_modules/zod/matrix-entry.mjs'
import { run as interpreted } from './restricted.mjs'

const treeOnly = {
  attach() {},
  guard() {},
  alloc(_schema, _payload, output) {
    return output
  },
}

export function run(input) {
  const options = config()
  const { memoizer, jitless } = options
  const hadMemoizer = Object.hasOwn(options, 'memoizer')
  const hadJitless = Object.hasOwn(options, 'jitless')
  config({ memoizer: treeOnly })
  try {
    return interpreted(input)
  } finally {
    if (hadMemoizer) options.memoizer = memoizer
    else delete options.memoizer
    if (hadJitless) options.jitless = jitless
    else delete options.jitless
  }
}
