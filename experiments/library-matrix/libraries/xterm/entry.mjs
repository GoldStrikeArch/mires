// The published headless build, by file: the package's `module` field names a file it does not ship.
// Its public Terminal wraps the core terminal that every xterm.js front end shares; the core class
// is only reachable through an instance.
import { Terminal } from '@xterm/headless/lib-headless/xterm-headless.mjs'

const probe = new Terminal()
export const CoreTerminal = probe._core.constructor
