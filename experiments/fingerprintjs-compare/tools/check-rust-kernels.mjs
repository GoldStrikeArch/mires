#!/usr/bin/env node
import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'
import { artifactPaths, compareRoot, loadRegistry } from './ports.mjs'

const { oracle, ports } = await loadRegistry()
for (const port of [oracle, ...ports.filter(port => port.family === 'rust')]) {
  const file = artifactPaths(resolve(compareRoot, port.dist)).esmMin
  for (const [check, script] of [['kernels', 'check-oss-kernels'], ['seeds', 'check-seed-boundaries']]) {
    const output = resolve(compareRoot, 'results', port.id, check + '.json')
    console.log(port.id, check)
    execFileSync(process.execPath, [resolve(compareRoot, '../tools', script + '.mjs'), file, output], { stdio: 'inherit' })
  }
}
