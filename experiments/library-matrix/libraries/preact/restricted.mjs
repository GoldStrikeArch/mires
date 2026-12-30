// The npm source without the branches the app never takes (see CONTRACT.md).
import * as preact from './restricted/index.mjs'
import { createRun } from './app.mjs'

export const run = createRun(preact)
