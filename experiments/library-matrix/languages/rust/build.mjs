#!/usr/bin/env node
import { parse } from 'acorn'
import { buildMires } from './compile.mjs'
import {
  main, openPort, packageVersion, resolve, rollupBundle, stageSources,
  terser, versionOf, writeBuildInfo, writeDist, writeFileSync,
} from '../common.mjs'

await main(async () => {
  const port = openPort('rust')
  const stage = stageSources(port)
  const entry = resolve(stage, port.manifest.entry || 'src/lib.rs')
  const name = port.manifest.crateName || 'matrix_' + port.library.replaceAll('-', '_')
  const profile = 'release-speed'
  const dir = resolve(port.workDir, 'compile')
  const { program, compiler, args } = buildMires({ dir, entry, name, profile })
  const facade = resolve(dir, 'facade.js')
  writeFileSync(facade, `export { matrix_run as run } from './${name}.mjs'\n`)
  const bundle = await rollupBundle(facade)
  if (bundle.warnings.length) throw Error(bundle.warnings.join('\n'))
  const ecma = profile === 'release-size' ? 2018 : 2020
  const settings = { ecma, module: true, safari10: true, format: { comments: false } }
  const min = await terser(bundle.code, settings)
  parse(min, { sourceType: 'module', ecmaVersion: ecma })
  await writeDist(port, {
    min, readable: bundle.code,
    meta: {
      family: 'rust', variant: profile,
      toolchain: { compiler: 'cargo-mires', ...compiler, rustc: versionOf('rustc', ['--version']),
        rollup: packageVersion('rollup'), terser: packageVersion('terser') },
      settings: { panic: 'abort', ecma, profile, terser: settings, runtime: 'inline' },
      attribution: { unit: 'Rollup rendered bytes, including runtime', program: bundle.modules[program] },
    },
  })
  writeBuildInfo(port, { compiler, args })
})
