import * as upstream from '../../node_modules/prosemirror-transform/matrix-restricted.mjs'
import { createRun } from './program.mjs'

export const run = createRun(upstream)
