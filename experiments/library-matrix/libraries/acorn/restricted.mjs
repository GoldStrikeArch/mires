// The same parser without `catchStackOverflow`, which the ports leave out (see CONTRACT.md). The published
// source with only that part removed (MIT, see the package's LICENSE).
import { parse } from './restricted/acorn.mjs'
import { createRun } from './program.mjs'

export const run = createRun(parse)
