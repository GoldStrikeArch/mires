import { appendFileSync, cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { rollup } from 'rollup'
import { minify } from 'terser'
import { buildMires } from '../languages/rust/compile.mjs'
import { harnessRoot, repositoryRoot, sha256 } from '../tools/lib/registry.mjs'

export const output = resolve(repositoryRoot, 'build/library-stress')
export const source = resolve(harnessRoot, 'stress')
export function save(name, content) {
  mkdirSync(output, { recursive: true })
  const path = resolve(output, name)
  writeFileSync(path, content)
  return path
}

export async function bundle(entry, name) {
  const build = await rollup({ input: entry, onwarn(warning) {
    if (!['CIRCULAR_DEPENDENCY', 'THIS_IS_UNDEFINED'].includes(warning.code)) throw Error(warning.message)
  } })
  try {
    const { output: chunks } = await build.generate({ format: 'es' })
    if (chunks.length !== 1 || chunks[0].imports.length || chunks[0].dynamicImports.length) throw Error('Expected standalone module')
    const { code } = await minify(chunks[0].code, { module: true, safari10: true, format: { comments: false } })
    if (!code) throw Error('Empty bundle')
    return save(name + '-' + sha256(code) + '.mjs', code)
  } finally {
    await build.close()
  }
}

export async function buildAdapter(id) {
  if (id === 'lz-string') {
    const dir = resolve(output, 'pack')
    cpSync(resolve(harnessRoot, 'ports/lz-string/rust/src'), resolve(dir, 'src'), { recursive: true })
    const entry = resolve(dir, 'src/lib.rs')
    appendFileSync(entry, '\n' + readFileSync(resolve(source, 'pack.rs'), 'utf8'))
    const { compiler } = buildMires({ dir, entry, name: 'pack_string' })
    const facade = save('pack/facade.mjs', "export {pack as run} from './pack_string.mjs'\n")
    return { path: await bundle(facade, 'pack'), compiler, reference: resolve(source, 'pack.mjs'), form: 'string' }
  }
  if (id !== 'minisearch') return null
  const dir = resolve(output, 'session')
  const src = resolve(dir, 'src')
  cpSync(resolve(harnessRoot, 'ports/minisearch/rust/src'), src, { recursive: true })
  appendFileSync(resolve(src, 'boundary.rs'), '\n' + readFileSync(resolve(source, 'session.rs'), 'utf8'))
  const entry = resolve(src, 'lib.rs')
  appendFileSync(entry, `
#[js_export]
pub fn create_session(options: JsValue, documents: JsValue) -> JsValue {
    boundary::session(options, documents)
}
`)
  const { compiler } = buildMires({ dir, entry, name: 'search_session' })
  const facade = save('session/facade.mjs', "export {create_session as createSession} from './search_session.mjs'\n")
  return { path: await bundle(facade, 'session'), compiler, reference: resolve(source, 'session.mjs'), form: 'json' }
}
