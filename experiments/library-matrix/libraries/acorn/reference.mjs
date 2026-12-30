// Reference adapter: the installed acorn.
import { parse } from '../../node_modules/acorn/dist/acorn.mjs'
import { createRun } from './program.mjs'

export const run = createRun(parse)
