// The published components, driven by real keyboard, input and pointer events (see CONTRACT.md).
import * as library from '../../node_modules/cmdk/matrix-entry.mjs'
import { createRun } from './program.mjs'

export const run = createRun(library)
