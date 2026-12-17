#!/usr/bin/env node
import { runInPage } from '../../tools/run-in-page.mjs'
import { validateMetrics, validatePairs } from './observations.mjs'
import { randomUUID } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { execFileSync } from 'node:child_process'
import { artifactPaths, compareRoot, parseArgs, resolvePort, rustRoot } from './ports.mjs'
import { startServer } from '../../fingerprintjs-rust/tools/static-server.mjs'
import { browserIdentity, createDriver } from '../../fingerprintjs-rust/tests/webdriver.mjs'
import { sha256 } from '../../fingerprintjs-rust/tools/common.mjs'

const options = parseArgs()
const port = await resolvePort(options)
const runId = options['run-id'] ?? randomUUID()
const output = resolve(options.output || resolve(compareRoot, 'results', port.id, 'bench'))
const browsers = String(options.browsers || options.browser || 'chrome').split(',')
const scenarios = String(options.scenarios || 'idle').split(',')
const runs = Number(options.runs ?? 30)
const warmups = Number(options.warmups ?? 4)
if (!Number.isSafeInteger(runs) || runs < 2 || runs % 2 || !Number.isSafeInteger(warmups) || warmups < 0) {
  throw Error('Choose a positive even run count and nonnegative warmups')
}
if (new Set(browsers).size !== browsers.length || browsers.some(b => !['chrome', 'firefox', 'safari'].includes(b))) {
  throw Error('Choose distinct supported browsers')
}
if (new Set(scenarios).size !== scenarios.length || scenarios.some(s => !['idle', 'cpu', 'dom'].includes(s))) throw Error('Unknown scenario')
const minified = options.minified !== 'false'
const variant = minified ? 'esmMin' : 'esm'
const oracleRoot = resolve(compareRoot, '../fingerprintjs')
const files = { boundary: artifactPaths(port.dist)[variant], upstream: artifactPaths(resolve(oracleRoot, 'dist'))[variant] }
await mkdir(output, { recursive: true })
// An interrupted run must not reuse an earlier browser's observations.
await writeFile(resolve(output, 'selection.json'), JSON.stringify({ runId, browsers }) + '\n')
const checks = resolve(output, 'parity')
execFileSync(process.execPath, [resolve(rustRoot, 'tests/differential.mjs'), '--candidate', files.boundary,
  '--browsers', browsers.join(','), '--output', checks, ...(minified ? ['--minified', '--timing-gate'] : [])], { stdio: 'inherit' })

async function measure(path, scenario) {
  const response = await fetch(path)
  if (!response.ok) throw Error(response.statusText)
  const url = URL.createObjectURL(await response.blob())
  const load = () => {
    if (scenario === 'cpu') {
      const stop = performance.now() + 4
      while (performance.now() < stop) { /* fixed main-thread load */ }
    } else {
      const box = document.createElement('section')
      box.textContent = 'test '.repeat(1000)
      document.body.append(box)
      box.getBoundingClientRect()
      box.remove()
    }
  }
  const timer = scenario === 'idle' ? null : setInterval(load, 16)
  try {
    const start = performance.now()
    const fp = await import(url)
    const evaluated = performance.now()
    const agent = await fp.load({ monitoring: false, delayFallback: 0 })
    const ready = performance.now()
    const result = await agent.get()
    const complete = performance.now()
    const id = result.visitorId
    const end = performance.now()
    if (typeof id !== 'string' || !id.length) throw Error('Missing visitorId')
    return { id, components: Object.keys(result.components), metrics: {
      evaluate: evaluated - start, load: ready - evaluated, getImmediate: complete - ready,
      hashLazy: end - complete, total: end - start,
    } }
  } finally {
    clearInterval(timer)
    URL.revokeObjectURL(url)
  }
}

for (const browser of browsers) {
  const parity = JSON.parse(await readFile(resolve(checks, browser + '.json')))
  const routes = { '/index.html': { body: '<!doctype html><body></body>' } }
  for (const [key, path] of Object.entries(files)) {
    const body = await readFile(path)
    if (sha256(body) !== parity.artifacts[key === 'boundary' ? 'candidate' : key].sha256) throw Error('Bundle changed after parity check')
    routes['/' + key + '.js'] = { body }
  }
  const server = await startServer(routes)
  try {
    const driver = await createDriver(browser, oracleRoot)
    try {
      const identity = await browserIdentity(driver)
      const records = []
      for (const scenario of scenarios) {
        for (let round = -warmups; round < runs; round++) {
          const order = round % 2 ? ['boundary', 'upstream'] : ['upstream', 'boundary']
          let previous
          for (const implementation of order) {
            await driver.get(server.origin + '/index.html')
            const capture = await runInPage(driver, measure, '/' + implementation + '.js', scenario)
            const { id, components, metrics } = capture
            validateMetrics(metrics)
            if (typeof id !== 'string' || !id || !Array.isArray(components) || !components.length) {
              throw Error('Invalid fingerprint capture')
            }
            const key = JSON.stringify([id, components])
            if (previous && previous !== key) throw Error('Fingerprint or component order changed within pair')
            previous = key
            if (round >= 0) records.push({ implementation, scenario, round, metrics })
          }
        }
      }
      const receipt = { runId, port: port.id, browser: identity, scenarios, minified, runs, warmups, sourceNameDifferences: parity.comparison.differences.length,
        generatedAt: new Date().toISOString(), artifacts: parity.artifacts, records }
      validatePairs(receipt)
      await writeFile(resolve(output, browser + '.json'), JSON.stringify(receipt, null, 2) + '\n')
      console.log(port.id, browser, records.length, 'verified observations')
    } finally {
      await driver.quit()
    }
  } finally {
    await server.close()
  }
}
