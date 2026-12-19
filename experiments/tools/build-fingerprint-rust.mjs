import { copyFile, mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { resolve, basename } from 'node:path'
import { rollup } from 'rollup'
import { minify } from 'terser'
import { parse } from 'acorn'
import { buildMires } from '../library-matrix/languages/rust/compile.mjs'
import { args } from '../fingerprintjs-rust/tools/common.mjs'

export async function buildFingerprint(artifactRoot) {
  const options = args()
  const family = basename(artifactRoot)
  const idiomatic = family === 'fingerprintjs-rust'
  const hybrid = family === 'fingerprintjs-rust-hybrid'
  const scheduler = options.scheduler || (idiomatic ? 'all' : 'boundary')
  if (!(idiomatic ? ['boundary', 'fiber', 'all'] : ['boundary']).includes(scheduler)) throw Error('Invalid scheduler')
  for (const key of Object.keys(options)) {
    if (!['_', 'scheduler', 'profile', 'output'].includes(key)) throw Error('Unknown option: ' + key)
  }
  const oracleRoot = resolve(artifactRoot, '../fingerprintjs')
  const entry = resolve(artifactRoot, 'src/entry.rs')
  const manifest = parseExportManifest(await readFile(entry, 'utf8'))
  const banner = makeBanner(await readFile(resolve(artifactRoot, 'LICENSE'), 'utf8'))
  const dist = resolve(options.output || resolve(artifactRoot, 'dist'))
  for (const variant of scheduler === 'all' ? ['boundary', 'fiber'] : [scheduler]) {
    const outputRoot = idiomatic ? resolve(dist, variant) : dist
    const dir = resolve(artifactRoot, 'target/js-build', variant)
    const { program, compiler, args: compilerArgs } = buildMires({
      dir, entry, name: family.replaceAll('-', '_') + '_' + variant, profile: options.profile,
      dependency: { name: family + '-experiment', path: artifactRoot },
      cfg: variant === 'fiber' ? ['fingerprint_fiber'] : [],
    })
    const raw = resolve(outputRoot, 'raw')
    await mkdir(raw, { recursive: true })
    await copyFile(program, resolve(raw, 'program.js'))
    if (hybrid) {
      for (const file of ['canonical.js', 'hash.js', 'graphics.js', 'probes.js']) {
        await copyFile(resolve(artifactRoot, 'js', file), resolve(raw, file))
      }
    }
    const facade = resolve(raw, 'facade.js')
    await writeFile(facade, makeFacade(manifest))
    const bundle = await rollup({ input: facade, onwarn(warning) { throw Error(warning.message) } })
    const formats = [
      ['es', 'fp.esm.js'],
      ['cjs', 'fp.cjs.js'],
      ['iife', 'fp.js'],
      ['umd', 'fp.umd.js'],
    ]
    const chunks = new Map()
    for (const [format, file] of formats) {
      const generated = await bundle.generate({
        format,
        name: 'FingerprintJS',
        exports: 'named',
        banner,
      })
      const code = generated.output.find((output) => output.type === 'chunk')?.code
      if (!code) throw new Error(`Rollup produced no ${format} chunk for ${variant}`)
      chunks.set(format, code)
      await writeFile(resolve(outputRoot, file), code)
    }
    await bundle.close()

    for (const [format, file] of [
      ['es', 'fp.esm.min.js'],
      ['iife', 'fp.min.js'],
      ['umd', 'fp.umd.min.js'],
    ]) {
      const sourceFile = file.replace('.min.js', '.js')
      const result = await minify({ [sourceFile]: chunks.get(format) }, {
        ecma: 2018,
        module: format === 'es',
        format: { comments: false, preamble: banner },
        safari10: true,
        sourceMap: { filename: file, includeSources: true, url: `${file}.map` },
      })
      if (!result.code || !result.map) throw new Error(`Terser produced incomplete ${format} output for ${variant}`)
      await Promise.all([
        writeFile(resolve(outputRoot, file), `${result.code}\n`),
        writeFile(resolve(outputRoot, `${file}.map`), `${result.map}\n`),
      ])
    }

    await copyFile(resolve(oracleRoot, 'dist/fp.d.ts'), resolve(outputRoot, 'fp.d.ts'))
    await writeFile(resolve(outputRoot, 'variant.json'), JSON.stringify({ family, variant, compiler, compilerArgs }, null, 2))
    for (const file of ['fp.js', 'fp.min.js', 'fp.umd.js', 'fp.umd.min.js', 'fp.cjs.js', 'fp.esm.js', 'fp.esm.min.js']) {
      parse(await readFile(resolve(outputRoot, file), 'utf8'), { ecmaVersion: 2018, sourceType: file.includes('.esm.') ? 'module' : 'script' })
    }
    if (idiomatic && variant === 'boundary') {
      for (const file of await readdir(outputRoot)) {
        if (file.startsWith('fp.')) await copyFile(resolve(outputRoot, file), resolve(dist, file))
      }
    }
  }
}

function toCamelCase(name) {
  return name.replace(/_([a-z0-9])/g, (_, ch) => ch.toUpperCase())
}

function makeFacade(exportManifest) {
  const roots = [...exportManifest.map(([, root]) => root), 'fp_sources']
  const imports = roots.map((root) => {
    const exported = toCamelCase(root)
    return exported === root ? root : `${exported} as ${root}`
  })
  const wrappers = exportManifest.map(([name, root, arity, defaultAt, localName = name]) => {
    const arguments_ = ['a', 'b', 'c', 'd'].slice(0, arity)
    const parameters = arguments_.map((argument, index) =>
      index === defaultAt ? `${argument} = undefined` : argument,
    )
    return `function ${localName}(${parameters.join(', ')}) { return ${root}(${arguments_.join(', ')}) }`
  }).join('\n')
  const aliases = exportManifest
    .filter(([name, , , , localName = name]) => name !== localName)
    .map(([name, , , , localName]) => `const ${name} = ${localName}`)
    .join('\n')
  const exports = [
    ...exportManifest.map(([name]) => name),
    'sources',
  ].sort()
  return [
    `import { ${imports.join(', ')} } from './program.js'`,
    '',
    wrappers,
    aliases,
    'const sources = fp_sources()',
    'const defaultExport = { load, hashComponents, componentsToDebugString }',
    '',
    `export { ${exports.join(', ')} }`,
    'export default defaultExport',
    '',
  ].join('\n')
}

function parseExportManifest(source) {
  const start = source.indexOf('const PACKAGE_EXPORTS:')
  const end = source.indexOf('];', start)
  if (start < 0 || end < 0) throw new Error('entry.rs has no PACKAGE_EXPORTS manifest')
  const entries = []
  const tuple = /\(\s*"([^"]+)",\s*"([^"]+)",\s*(\d+),\s*(-?\d+),\s*"([^"]+)"\s*,?\s*\)/g
  for (const match of source.slice(start, end).matchAll(tuple)) {
    const [, name, root, arity, defaultAt, localName] = match
    entries.push([name, root, Number(arity), Number(defaultAt), localName])
  }
  if (entries.length === 0) throw new Error('entry.rs PACKAGE_EXPORTS manifest is empty')
  return entries
}

function makeBanner(licenseText) {
  const body = licenseText.trim().split('\n').map((line) => ` * ${line}`).join('\n')
  return [
    '/**',
    ' * FingerprintJS 5.2.0 compatibility experiment compiled from Rust',
    ' * Unpublished research artifact; not an official FingerprintJS release.',
    ' *',
    ' * Licensed under MIT License',
    ' *',
    body,
    ' */',
  ].join('\n')
}
