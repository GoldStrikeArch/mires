// The same package without the dialog, the loading indicator, `asChild`, forwarded refs, `defaultValue`
// and the application's own key handler: the features the ports leave out. The published source with
// only those parts removed (MIT, see the package's LICENSE.md).
import * as library from './restricted/command.mjs'
import { createRun } from './program.mjs'

export const run = createRun(library)
