import { readFile, writeFile } from 'node:fs/promises'
import { minify } from 'terser'

const dist = new URL('../fingerprintjs/dist/', import.meta.url)
const source = await readFile(new URL('fp.esm.js', dist), 'utf8')
const { code } = await minify(source, { module: true, safari10: true, format: { comments: false } })
if (!code) throw Error('Missing minified oracle')
await writeFile(new URL('fp.esm.min.js', dist), code + '\n')
