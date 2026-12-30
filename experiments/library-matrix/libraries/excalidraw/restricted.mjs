// The same program on the same build without the work on bindings that no port has (CONTRACT.md).
import * as upstream from './upstream-restricted.mjs'
import { createRun } from './program.mjs'

export const run = createRun(upstream)
