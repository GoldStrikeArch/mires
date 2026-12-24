#!/usr/bin/env node
import { parse } from 'acorn'
import { buildMires } from './compile.mjs'
import {
  main, openPort, packageVersion, reactPlugin, resolve, rollupBundle, stageSources,
  terser, versionOf, writeBuildInfo, writeDist, writeFileSync,
} from '../common.mjs'

await main(async () => {
  const port = openPort('rust')
  const stage = stageSources(port)
  const entry = resolve(stage, port.manifest.entry || 'src/lib.rs')
  const name = port.manifest.crateName || 'matrix_' + port.library.replaceAll('-', '_')
  const profile = 'release-speed'
  const dir = resolve(port.workDir, 'compile')
  const { program, compiler, args, settings } = buildMires({ dir, entry, name, profile, dependencies: port.manifest.dependencies })
  const facade = resolve(dir, 'facade.js')
  writeFileSync(facade, `export { matrixRun as run } from './${name}.mjs'\n`)
  const bundle = await rollupBundle(facade, { plugins: port.manifest.react ? [reactPlugin()] : [] })
  if (bundle.warnings.length) throw Error(bundle.warnings.join('\n'))
  const minifier = { ecma: settings.ecma, module: true, safari10: true, format: { comments: false } }
  const min = await terser(bundle.code, minifier)
  parse(min, { sourceType: 'module', ecmaVersion: settings.ecma })
  await writeDist(port, {
    min, readable: bundle.code,
    meta: {
      family: 'rust', variant: profile,
      toolchain: { compiler: 'cargo-mires', ...compiler, rustc: versionOf('rustc', ['--version']),
        rollup: packageVersion('rollup'), terser: packageVersion('terser') },
      settings: { ...settings, terser: minifier },
      attribution: { unit: 'Rollup rendered bytes, including runtime', program: bundle.modules[program] },
    },
  })
  writeBuildInfo(port, { compiler, args })
})
