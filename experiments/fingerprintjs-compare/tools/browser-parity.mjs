// A top-level page can also run the contracts in Safari without Remote Automation.
// Navigate between captures so module caches, globals and DOM state cannot leak.
import { execFileSync } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { once } from 'node:events'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { compareContracts } from '../../fingerprintjs-rust/tests/compare.mjs'
import { browserIdentity, createDriver } from '../../tools/webdriver.mjs'
import { buildReceiptFor } from './build-receipt.mjs'
import { compareRoot, loadRegistry, oracleRoot, rustRoot } from './ports.mjs'

const registry = await loadRegistry()
const { values: { browser, minified }, positionals: ports } = parseArgs({
  allowPositionals: true,
  options: { browser: { type: 'string', default: 'safari' }, minified: { type: 'boolean' } },
})
if (!['safari', 'chrome', 'firefox'].includes(browser)) throw Error('Unknown browser ' + browser)
const filename = minified ? 'fp.esm.min.js' : 'fp.esm.js'
const files = new Map([
  ['contract.js', await readFile(resolve(rustRoot, 'tests/browser/contract.js'))],
  ['extended.js', await readFile(resolve(compareRoot, 'tools/feature-parity-contract.js'))],
])
const tasks = []
const hashes = {}
const buildReceipts = {}
for (const port of [registry.oracle, ...registry.ports]) {
  const data = await readFile(resolve(compareRoot, port.dist, filename))
  files.set(port.id + '.js', data)
  const br = buildReceiptFor(port)
  hashes[port.id] = { sha256: createHash('sha256').update(data).digest('hex'), buildReceiptDigest: br.digest, sourceDigest: br.sourceInventory.digest, complete: br.complete }
  buildReceipts[port.id] = br
}
const harnessHash = createHash('sha256').update(await readFile(new URL(import.meta.url))).digest('hex')
for (const id of ports.length ? ports : registry.ports.map(p => p.id)) {
  if (!registry.ports.some(p => p.id === id)) throw Error('Unknown port ' + id)
  for (const phase of ['differential', 'feature-parity-extended']) {
    const order = phase === 'differential' ? ['upstream', 'candidate', 'candidate', 'upstream'] : ['upstream', 'candidate']
    const captures = { upstream: [], candidate: [] }
    for (const [step, side] of order.entries()) {
      tasks.push({ id, phase, side, captures, last: step === order.length - 1 })
    }
  }
}

const root = '/' + randomUUID() + '/'
let driver, identity
let index = 0
let origin
let timeout
const { promise, resolve: finish, reject: fail } = Promise.withResolvers()
const server = createServer((req, res) => {
  handle(req, res).catch(error => {
    res.writeHead(500).end()
    fail(error)
  })
})
function findTimeoutLabels(value, out = []) {
  if (!value || typeof value !== 'object') return out
  if (value.$type === 'timeout') {
    out.push(String(value.label ?? 'unknown'))
    return out
  }
  if (Array.isArray(value)) {
    for (const item of value) findTimeoutLabels(item, out)
  } else {
    for (const child of Object.values(value)) findTimeoutLabels(child, out)
  }
  return out
}

function countAudioTimeouts(captures, phase) {
  let count = 0
  for (const capture of captures) {
    if (phase === 'differential') {
      if (capture?.builtins?.first?.components?.structure?.audio?.value === -3) count++
      if (capture?.builtins?.second?.components?.structure?.audio?.value === -3) count++
    } else {
      if (capture?.unstable?.audioResult === -3) count++
      for (const branch of ['disabled', 'loadOption', 'getOption']) {
        for (const log of capture?.debug?.[branch]?.logs ?? []) {
          if (log?.audioTimedOut === true) count++
        }
      }
    }
  }
  return count
}

function resetTimeout() {
  clearTimeout(timeout)
  timeout = setTimeout(() => fail(Error(`No ${browser} capture for step ${index}`)), 90000)
}

async function handle(req, res) {
  res.setHeader('Cache-Control', 'no-store')
  if (!req.url.startsWith(root)) return res.writeHead(404).end()
  const route = req.url.slice(root.length).split('?')[0]
  if (files.has(route)) return res.writeHead(200, { 'Content-Type': 'text/javascript' }).end(files.get(route))
  if (route === 'done') return res.end('FingerprintJS comparisons complete. You can close this tab.')
  if (route !== String(index)) return res.writeHead(404).end()
  const { id, phase, side, captures, last } = tasks[index]
  if (req.method === 'GET') {
    const file = (side === 'upstream' ? registry.oracle.id : id) + '.js'
    const capture = phase === 'differential' ? 'captureContract' : 'captureFeatureParity'
    return res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(`<!doctype html>
      <title>FingerprintJS checks</title><body>
      <script src="contract.js"></script><script src="extended.js"></script>
      <script>
        async function send(result) {
          const response = await fetch(location.href, { method: 'POST', body: JSON.stringify(result) })
          if (response.ok) location.replace(await response.text())
        }
        ${capture}('./${file}').then(value => send({value}), error => send({error:String(error), stack:error.stack}))
      </script>`)
  }
  const version = /Version\/([\d.]+).*Safari\//.exec(req.headers['user-agent'])?.[1]
  if ((!identity && !version) || req.method !== 'POST' || req.headers.origin !== origin) return res.writeHead(403).end()
  let body = ''
  req.setEncoding('utf8')
  for await (const chunk of req) body += chunk
  const { value, error, stack } = JSON.parse(body)
  if (error || !(phase === 'differential' ? value?.builtins?.first : value?.agent?.get)) throw Error(`${id} ${phase} ${side}: ${error} ${stack}`)
  if (body.includes('"$type":"timeout"')) {
    const labels = findTimeoutLabels(value)
    throw Error(`${id} ${phase} ${side} did not settle (timeouts: ${labels.join(', ') || 'unknown'})`)
  }
  captures[side].push(value)
  if (last) {
    const comparison = compareContracts(captures.upstream, captures.candidate)
    const audioTimeouts = {
      upstream: countAudioTimeouts(captures.upstream, phase),
      candidate: countAudioTimeouts(captures.candidate, phase),
    }
    const script = phase === 'differential' ? 'contract.js' : 'extended.js'
    const result = {
      contractHash: createHash('sha256').update(files.get(script)).digest('hex'),
      harnessSha256: harnessHash,
      oracleCommit: buildReceipts[registry.oracle.id]?.oracle?.commit ?? null,
      schema: 2, generatedAt: new Date().toISOString(), port: { id },
      browser: identity ?? { name: 'safari', version }, repetitions: captures.upstream.length,
      artifacts: { upstream: hashes[registry.oracle.id], candidate: hashes[id] },
      audioTimeouts,
      comparison,
    }
    const dir = resolve(compareRoot, 'results', id, minified ? phase + '-minified' : phase)
    await mkdir(dir, { recursive: true })
    await writeFile(resolve(dir, browser + '.json'), JSON.stringify(result, null, 2) + '\n')
    const audioNote = audioTimeouts.upstream || audioTimeouts.candidate
      ? ` (audio -3 timeouts: upstream=${audioTimeouts.upstream} candidate=${audioTimeouts.candidate})`
      : ''
    console.log(id, phase, comparison.differences.length, 'differences' + audioNote)
    if (comparison.differences.length) process.exitCode = 1
  }
  ++index
  resetTimeout()
  res.end(index === tasks.length ? 'done' : String(index))
  if (index === tasks.length) setTimeout(finish, 1000)
}

server.listen(0, '127.0.0.1')
await once(server, 'listening')
try {
  origin = 'http://127.0.0.1:' + server.address().port
  const url = origin + root + '0'
  if (browser === 'safari') {
    resetTimeout()
    execFileSync('open', ['-a', 'Safari', url])
  } else {
    driver = await createDriver(browser, oracleRoot)
    identity = await browserIdentity(driver)
    resetTimeout()
    await driver.get(url)
  }
  await promise
} finally {
  clearTimeout(timeout)
  server.close()
  await driver?.quit()
}
