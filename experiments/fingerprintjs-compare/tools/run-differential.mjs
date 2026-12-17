#!/usr/bin/env node

import { mkdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { spawnSync } from 'node:child_process'

import { artifactPaths, compareRoot, loadRegistry, parseArgs, resolvePort, rustRoot } from './ports.mjs'

const options = parseArgs()
if (options.all && (options.output || options.port || options.dir)) throw Error('Choose either --all or a single candidate')
const ports = options.all
  ? (await loadRegistry()).ports.filter(p => p.runtimeDefault || p.family === 'rust')
  : [options]
for (const item of ports) {
  const port = await resolvePort(options.all ? { port: item.id } : item)
  await compare(port)
}

async function compare(port) {
  const files = artifactPaths(port.dist)
  const output = resolve(
    options.output || resolve(compareRoot, 'results', port.id, options.minified ? 'differential-minified' : 'differential'),
  )
  await mkdir(output, { recursive: true })

  const script = resolve(rustRoot, 'tests/differential.mjs')
  const args = [
    script,
    '--candidate',
    options.minified ? files.esmMin : files.esm,
    '--oracle',
    resolve(compareRoot, '../fingerprintjs'),
    '--output',
    output,
  ]
  if (options.minified) args.push('--minified')
  if (options.browsers) args.push('--browsers', String(options.browsers))
  if (options.browser) args.push('--browser', String(options.browser))
  if (options.repetitions) args.push('--repetitions', String(options.repetitions))
  if (options.headed === true) args.push('--headed')

  const result = spawnSync(process.execPath, args, { stdio: 'inherit' })
  if (result.status !== 0) {
    process.exit(result.status ?? 1)
  }
  console.log(`differential written to ${output} for ${port.id}`)
}
