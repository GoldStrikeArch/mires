// Big inputs for tools/stress.mjs: real bundles from node_modules and one seeded generated program.
import { readFileSync } from 'node:fs'

import { program } from './corpus/program.mjs'

const installed = (path) => readFileSync(new URL(`../../node_modules/${path}`, import.meta.url), 'utf8')
const input = (sources, options = {}) => ({
  sources, sourceType: 'script', ecmaVersion: 2026, locations: false, ranges: false, comments: false, detail: false, ...options,
})

export function load() {
  return [
    { id: 'typescript', note: 'typescript.js, 9 MB', input: input([installed('typescript/lib/typescript.js')]) },
    {
      id: 'bundles-locations', note: 'typescript.js and four bundles, 13 MB, with locations, ranges and comments',
      input: input(['typescript/lib/typescript.js', 'react-dom/cjs/react-dom-client.development.js', 'rollup/dist/shared/rollup.js',
        'terser/dist/bundle.min.js', '@xterm/xterm/lib/xterm.js'].map(installed), { locations: true, ranges: true, comments: true }),
    },
    { id: 'generated', note: 'a seeded generated program, 24 MB', input: input([program(7, 24e6)]) },
  ]
}
