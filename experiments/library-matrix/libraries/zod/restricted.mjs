// The same package and program without the two parts that the ports leave out:
// - `jitless: true` sends objects through Zod's interpreted parser, the one the ports implement. The setting is read
//   when a schema is built.
// - Zod's own `_safeParse` gets a class that only keeps the issues, where the package builds a subclass of Error with a
//   stack trace. The program reads nothing but `issues`.
import * as z from '../../node_modules/zod/matrix-entry.mjs'
import { program } from './program.mjs'

class Issues {
  constructor(issues) {
    this.issues = issues
  }
}

const interpreted = program({ ...z, safeParse: z._safeParse(Issues) })

export function run(input) {
  z.config({ jitless: true })
  try {
    return interpreted(input)
  } finally {
    z.config({ jitless: false })
  }
}
