import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../../../', import.meta.url))
const bin = name => resolve(root, 'target/release', name)
const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex')

// Both compilation and receipt reuse must identify the exact same binaries.
export function compilerIdentity() {
  return {
    backend: hash(bin(process.platform === 'darwin' ? 'librustc_codegen_mires.dylib' : 'librustc_codegen_mires.so')),
    linker: hash(bin('mires-link')),
    cli: hash(bin('cargo-mires')),
  }
}

// `dependencies` maps crate names to a version requirement, a `workspace:<path>` crate of this
// repository, or an inline Cargo table.
const dependencyLine = ([name, spec]) => `${name} = ${spec.startsWith('workspace:') ? `{ path = ${JSON.stringify(resolve(root, spec.slice(10)))} }`
  : spec.startsWith('{') ? spec : JSON.stringify(spec)}`

export function buildMires({ dir, entry, name, dependency, dependencies = {}, cfg = [], profile = 'release-speed' }) {
  if (!['release-size', 'release-speed'].includes(profile)) throw Error('Expected release-size or release-speed')
  const manifest = resolve(dir, 'Cargo.toml')
  mkdirSync(dir, { recursive: true })
  writeFileSync(manifest, `[package]
name = "${name}"
version = "0.0.0"
edition = "2021"
publish = false
[workspace]
[lib]
path = ${JSON.stringify(entry)}
[dependencies]
mires = { path = ${JSON.stringify(resolve(root, 'mires'))} }
${dependency ? `${dependency.name} = { path = ${JSON.stringify(dependency.path)} }` : ''}
${Object.entries(dependencies).map(dependencyLine).join('\n')}
`)
  const before = compilerIdentity()
  const settings = { panic: 'abort', ecma: profile === 'release-size' ? 2018 : 2020, profile, runtime: 'inline' }
  const args = ['build', '--manifest-path', manifest, '--mires-root', root, '--profile', profile,
    '--panic', settings.panic, '--ecma-target', String(settings.ecma), '--runtime', settings.runtime,
    '--out-dir', dir, '--no-dts', '--no-source-map',
    '--target-dir', resolve(root, 'build/experiment-target'), ...cfg.flatMap(c => ['--cfg', c])]
  const env = { ...process.env }
  delete env.CARGO_INCREMENTAL
  execFileSync(bin('cargo-mires'), args, { env, cwd: root, stdio: 'inherit' })
  if (JSON.stringify(before) !== JSON.stringify(compilerIdentity())) throw Error('Mires binaries changed during compilation')
  return { program: resolve(dir, name + '.mjs'), compiler: before, args, settings }
}
