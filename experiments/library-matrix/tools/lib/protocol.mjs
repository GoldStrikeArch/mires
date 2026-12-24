// Node and browser timing use the same protocol. The driver runs prepareCell once
// per workload and engine in a separate process or page. The timed realm receives
// only a plan of call counts and digests. No measured instance is an oracle.
// Each arm receives fresh objects with the same values in the same order. A final
// disjoint challenge checks variants no other arm has seen, outside the measurements.
import { canonicalText, describeEnvironment, digestText, errorRecord, inputText, isThenable } from './canonical.mjs'

export const PROTOCOL_VERSION = 'library-matrix/9 (isolated oracle, matched batches)'

const MAX_ITERATIONS = 1_000_000
// Memory for the fresh input clones of one batch of timed calls (estimated at 4 bytes per
// character of the input's canonical JSON).
const INPUT_POOL_BYTES = 32 * 1024 * 1024
const now = () => globalThis.performance.now()

// Keeps every call's result observable so no engine can drop a call.
let sinkValue = 0
function sink(value) {
  sinkValue = (sinkValue + (value?.length ?? 1)) | 0
}

// Deterministic seed for one cell from the run seed and the cell's identity.
export function cellSeed(seed, ...parts) {
  let hash = 0x811c9dc5
  for (const byte of new TextEncoder().encode([seed, ...parts].join('/'))) hash = Math.imul(hash ^ byte, 0x01000193) >>> 0
  return hash
}

export function mulberry32(seed) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let value = state
    value = Math.imul(value ^ (value >>> 15), value | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
}

function shuffled(length, random) {
  const order = Array.from({ length }, (_, index) => index)
  for (let index = length - 1; index > 0; index--) {
    const other = Math.floor(random() * (index + 1))
    ;[order[index], order[other]] = [order[other], order[index]]
  }
  return order
}

// Williams design for n treatments: n rows for even n, 2n (each row and its reverse) for odd n.
// Each treatment appears once per row and equally often in each position, and each ordered pair of
// distinct treatments is adjacent equally often. For n = 2 it is AB, BA: the original protocol.
export function williamsRows(n) {
  if (n === 1) return [[0]]
  const first = [0]
  for (let low = 1, high = n - 1, takeLow = true; first.length < n; takeLow = !takeLow) first.push(takeLow ? low++ : high--)
  const rows = Array.from({ length: n }, (_, shift) => first.map((value) => (value + shift) % n))
  if (n % 2 === 1) rows.push(...rows.map((row) => [...row].reverse()))
  return rows
}

// Arm orders for `rounds` rounds in balanced blocks: each block is the Williams design with its
// rows shuffled and its labels permuted (seeded), so an order effect cancels across a block
// instead of landing on one arm by chance.
export function balancedOrders(armCount, rounds, random) {
  const orders = []
  while (orders.length < rounds) {
    const rows = williamsRows(armCount)
    const labels = shuffled(armCount, random)
    for (const row of shuffled(rows.length, random)) orders.push(rows[row].map((symbol) => labels[symbol]))
  }
  return orders.slice(0, rounds)
}

// Order statistics with the definition of browser-workloads run.mjs `summarize`.
export function summarize(values) {
  const sorted = [...values].sort((left, right) => left - right)
  const at = (quantile) => sorted[Math.max(0, Math.ceil(sorted.length * quantile) - 1)]
  return {
    count: sorted.length,
    min: sorted[0],
    p50: at(0.5),
    p95: at(0.95),
    // With fewer than 20 values the 95th percentile by this definition is the maximum.
    p95IsMax: sorted.length < 20,
    max: sorted.at(-1),
    mean: sorted.reduce((sum, value) => sum + value, 0) / sorted.length,
  }
}

const pause = () => new Promise((resolve) => setTimeout(resolve, 0))

// The plan is independent of arm order and compiler. Inputs are generated here
// and again in the measured realm, with digests checked at the sampled indices.
export async function prepareCell(config, hooks = {}) {
  try {
    const { run } = await import(config.referenceUrl)
    const variant = config.variantUrl ? (await import(config.variantUrl)).variant : null
    if (config.variantUrl && typeof variant !== 'function') throw Error('Missing variant export')
    const normalise = config.normalisationUrl ? (await import(config.normalisationUrl)).apply : value => value
    const hash = value => digestText(canonicalText(normalise(value), config.output.form))
    const invoke = async input => {
      const result = run(input)
      if (isThenable(result) !== Boolean(config.output.async)) throw Error('Reference violates async contract')
      return result
    }
    const base = await hash(await invoke(structuredClone(config.input)))
    if (base !== config.expectedChecksum) throw Error('Oracle disagrees with check receipt')
    const pickSeed = globalThis.crypto.getRandomValues(new Uint32Array(1))[0]
    const choose = mulberry32(pickSeed)
    // Prefer a preregistered batch length, so independently resumed runs and
    // different engines use exactly the same sequence. Calibrate other libraries
    // on the isolated JS reference only.
    let calls = config.fixedIterations
    if (calls === undefined) {
      let elapsed = 0
      calls = 0
      do {
        const input = structuredClone(config.input)
        const started = now()
        const result = run(input)
        if (isThenable(result)) await result
        elapsed += now() - started
        calls++
      } while (elapsed < config.minSampleMs && calls < MAX_ITERATIONS)
      calls = Math.max(config.baseIterations, calls)
    }
    if (!Number.isSafeInteger(calls) || calls < config.baseIterations || calls > MAX_ITERATIONS) throw Error('Invalid batch length')
    const rounds = config.warmups + config.samples
    const selected = Array.from({ length: rounds }, () => Math.floor(choose() * calls))
    const expected = {}
    if (variant) {
      const indices = new Set()
      for (const [round, pick] of selected.entries()) {
        indices.add(round * calls + pick + 1)
        indices.add((round + 1) * calls)
      }
      for (let i = 1; i <= config.challengeCount; i++) indices.add(rounds * calls + i)
      for (const k of indices) {
        hooks.heartbeat?.('oracle ' + k)
        const input = variant(structuredClone(config.input), k)
        const inputDigest = await digestText(inputText(input))
        expected[k] = { inputDigest, digest: await hash(await invoke(structuredClone(input))) }
      }
    }
    return { status: 'ok', plan: { base, calls, pickSeed, selected, expected } }
  } catch (error) {
    return { status: 'error', error: errorRecord(error) }
  }
}

// A lightweight page request also keeps the Safari controller polling while
// the host waits for AC power or quiet CPU readings between measurements.
export function checkVisibility() {
  return { status: 'ok', hidden: document.hidden }
}

export async function runCell(config, hooks = {}) {
  // Liveness for the caller's hang watchdog, at most every 250 ms (never inside a timed batch).
  let lastBeat = 0
  const beat = (label, force = false) => {
    if (typeof hooks.heartbeat !== 'function') return
    const time = now()
    if (!force && time - lastBeat < 250) return
    lastBeat = time
    hooks.heartbeat(label)
  }
  const result = {
    protocol: PROTOCOL_VERSION,
    library: config.library,
    port: config.port,
    case: config.case,
    design: config.design,
    seed: config.seed,
    warmups: config.warmups,
    samples: config.samples,
    minSampleMs: config.minSampleMs,
    baseIterations: config.baseIterations,
    output: config.output,
    environment: describeEnvironment(),
    status: 'ok',
  }
  let arms = []
  try {
    if (!(Array.isArray(config.arms) && config.arms.length >= 1)) throw new Error('a timing cell has at least one arm')
    if (!(Number.isInteger(config.samples) && config.samples >= 1)) throw new Error(`samples must be a positive integer (got ${config.samples})`)
    if (!(Number.isInteger(config.warmups) && config.warmups >= 0)) throw new Error(`warmups must be a non-negative integer (got ${config.warmups})`)
    if (!(Number.isFinite(config.minSampleMs) && config.minSampleMs > 0)) throw new Error(`minSampleMs must be a positive number (got ${config.minSampleMs})`)
    if (!(Number.isInteger(config.baseIterations) && config.baseIterations >= 1)) throw new Error(`baseIterations must be a positive integer (got ${config.baseIterations})`)
    const random = mulberry32(config.seed)
    const asynchronous = Boolean(config.output.async)
    const normalise = config.normalisationUrl ? (await import(config.normalisationUrl)).apply : (value) => value
    result.inputSha256 = await digestText(inputText(config.input))
    result.inputVerified = !config.expectedInputSha256 || config.expectedInputSha256 === result.inputSha256
    if (!result.inputVerified) return finish({ ...result, status: 'input-mismatch' }, arms)

    arms = config.arms.map(({ key, label, kind, url, sha256, sourceSha256 }) => ({ key, label, kind, url, sha256, sourceSha256 }))
    result.arms = arms
    result.importOrder = shuffled(arms.length, random).map((index) => arms[index].key)
    for (const key of result.importOrder) {
      const arm = arms.find((candidate) => candidate.key === key)
      beat(`import ${arm.key}`, true)
      const started = now()
      const module = await import(arm.url)
      arm.coldImportMs = now() - started
      arm.run = module.run
      if (typeof arm.run !== 'function') throw new Error(`${arm.url} does not export run()`)
    }
    // Bound the clone pool even for multi-megabyte inputs.
    const inputBytes = Math.max(64, 4 * inputText(config.input).length)
    const poolSize = Math.max(1, Math.min(MAX_ITERATIONS, Math.floor(INPUT_POOL_BYTES / inputBytes)))
    const variantModule = config.variantUrl ? await import(config.variantUrl) : null
    if (variantModule && typeof variantModule.variant !== 'function') throw new Error('the bench-variant module does not export variant(input, index)')
    result.inputPool = {
      estimatedBytesPerClone: inputBytes,
      clonesPerBatch: poolSize,
      rule: variantModule ? 'one distinct variant(input, k) per call (k never repeats within an arm), made outside the timed region' : 'one fresh structuredClone per call, made outside the timed region',
    }
    const makeInput = variantModule ? (k) => structuredClone(variantModule.variant(structuredClone(config.input), k)) : () => structuredClone(config.input)
    const fresh = () => structuredClone(config.input)
    const digestOf = async (value) => digestText(canonicalText(normalise(value), config.output.form))
    const contract = (arm, value) => {
      const thenable = isThenable(value)
      if (thenable !== asynchronous) throw new Error(`${arm.key} ${asynchronous ? 'returned a plain value for an async library' : 'returned a Promise for a synchronous library'}`)
      return thenable
    }
    const checksum = async (arm) => {
      beat(`${arm.key} validation`, true)
      const input = fresh()
      const started = now()
      let value = arm.run(input)
      if (contract(arm, value)) value = await value
      const milliseconds = now() - started
      return { digest: await digestOf(value), milliseconds }
    }
    for (const arm of arms) {
      const first = await checksum(arm)
      arm.checksum = first.digest
      arm.firstCallMs = first.milliseconds
    }
    result.checksumsAgree = arms.every((arm) => arm.checksum === arms[0].checksum)
    result.checksum = result.checksumsAgree ? arms[0].checksum : null
    result.checksumMatchesExpected = config.expectedChecksum ? result.checksum === config.expectedChecksum : null
    result.expectedChecksum = config.expectedChecksum ?? null
    result.expectedChecksumSource = config.expectedChecksumSource ?? null
    if (!result.checksumsAgree || result.checksumMatchesExpected === false) return finish({ ...result, status: 'checksum-mismatch' }, arms)
    if (config.mode === 'checksum') return finish(result, arms)

    const plan = config.plan
    if (!plan && variantModule) throw Error('Variants require an isolated oracle plan')
    const iterations = plan?.calls ?? config.baseIterations
    if (!Number.isSafeInteger(iterations) || iterations < config.baseIterations || iterations > MAX_ITERATIONS) throw Error('Invalid batch length')
    if (plan && (plan.base !== result.checksum || plan.selected.length !== config.samples + config.warmups)) throw Error('Oracle plan mismatch')
    if (plan) result.planDigest = await digestText(JSON.stringify(plan))
    result.pickSeed = plan?.pickSeed
    result.matchedInputs = true
    result.calibration = config.fixedIterations ? 'fixed' : plan ? 'isolated reference' : 'base'
    result.variantPicks = plan?.selected
    const kOf = sequence => sequence + 1
    const timedSync = (arm, iterations, pick) => {
      const run = arm.run
      let elapsed = 0
      let done = 0
      let picked
      let last
      while (done < iterations) {
        const count = Math.min(poolSize, iterations - done)
        const base = arm.nextVariant
        const pool = new Array(count)
        for (let index = 0; index < count; index++) pool[index] = makeInput(kOf(base + index))
        arm.nextVariant += count
        const local = pick - done
        const started = now()
        for (let index = 0; index < count; index++) {
          const value = run(pool[index])
          contract(arm, value)
          sink(value)
          if (index === local) picked = value
          last = value
        }
        elapsed += now() - started
        done += count
      }
      return { elapsed, kept: [['seeded random call', picked, kOf(arm.nextVariant - iterations + pick)], ['last call', last, kOf(arm.nextVariant - 1)]] }
    }
    const timedAsync = async (arm, iterations, pick) => {
      const run = arm.run
      let elapsed = 0
      let done = 0
      let picked
      let last
      while (done < iterations) {
        const count = Math.min(poolSize, iterations - done)
        const base = arm.nextVariant
        const pool = new Array(count)
        for (let index = 0; index < count; index++) pool[index] = makeInput(kOf(base + index))
        arm.nextVariant += count
        const local = pick - done
        const started = now()
        for (let index = 0; index < count; index++) {
          const pending = run(pool[index])
          contract(arm, pending)
          const value = await pending
          sink(value)
          if (index === local) picked = value
          last = value
        }
        elapsed += now() - started
        done += count
      }
      return { elapsed, kept: [['seeded random call', picked, kOf(arm.nextVariant - iterations + pick)], ['last call', last, kOf(arm.nextVariant - 1)]] }
    }
    const verify = async (arm, value, k, phase, round, which) => {
      let digest
      try {
        digest = await digestOf(value)
      } catch (error) {
        digest = `uncanonicalisable: ${error?.message ?? error}`
      }
      const expected = variantModule ? plan.expected[k]?.digest : result.checksum
      if (!expected || digest !== expected) {
        result.mismatch = { arm: arm.key, phase, round, output: which, ...(variantModule ? { variant: k } : {}), digest, expected }
        return false
      }
      arm.verifiedOutputs++
      return true
    }
    for (const arm of arms) {
      arm.nextVariant = 0
      arm.iterationsPerSample = iterations
      arm.verifiedOutputs = 0
      arm.sampleMs = []
    }
    result.order = []
    result.samplesBalanced = config.samples % williamsRows(arms.length).length === 0
    let sequence = 0
    for (const [phase, rounds] of [['warmup', config.warmups], ['sample', config.samples]]) {
      const orders = balancedOrders(arms.length, rounds, random)
      for (const [offset, order] of orders.entries()) {
        const round = offset + 1
        if (phase === 'sample') result.order.push(order.map(index => arms[index].label).join(''))
        const pick = plan?.selected[sequence] ?? 0
        if (!Number.isInteger(pick) || pick < 0 || pick >= iterations) throw Error('Invalid oracle output pick')
        if (variantModule) {
          for (const i of new Set([pick, iterations - 1])) {
            const k = kOf(sequence * iterations + i)
            if (await digestText(inputText(makeInput(k))) !== plan.expected[k]?.inputDigest) throw Error('Variant input mismatch at ' + k)
          }
        }
        const batch = []
        for (const index of order) {
          const arm = arms[index]
          beat(`${arm.key} ${phase} ${round}`)
          const run = asynchronous ? await timedAsync(arm, iterations, pick) : timedSync(arm, iterations, pick)
          if (phase === 'sample') {
            if (!(run.elapsed > 0 && Number.isFinite(run.elapsed))) throw Error(`${arm.key} sample below timer resolution`)
            arm.sampleMs.push(run.elapsed)
          }
          batch.push([arm, run.kept])
        }
        for (const [arm, kept] of batch) {
          for (const [which, value, k] of pick === iterations - 1 ? kept.slice(1) : kept) {
            if (!(await verify(arm, value, k, phase, round, which))) return finish({ ...result, status: 'output-mismatch' }, arms)
          }
        }
        sequence++
        await pause()
      }
    }
    if (variantModule) {
      for (const [index, arm] of arms.entries()) {
        const k = kOf(sequence * iterations + index)
        beat(arm.key + ' disjoint variant', true)
        const input = makeInput(k)
        if (await digestText(inputText(input)) !== plan.expected[k]?.inputDigest) throw Error('Challenge input mismatch at ' + k)
        let value = arm.run(input)
        if (contract(arm, value)) value = await value
        if (!(await verify(arm, value, k, 'challenge', 1, 'disjoint call'))) return finish({ ...result, status: 'output-mismatch' }, arms)
        arm.challengeVariant = k
      }
    }
    for (const arm of arms) {
      arm.finalChecksum = (await checksum(arm)).digest
      arm.sampleSummary = summarize(arm.sampleMs)
      arm.perCallMs = summarize(arm.sampleMs.map((value) => value / arm.iterationsPerSample))
    }
    result.deterministic = arms.every((arm) => arm.finalChecksum === result.checksum)
    // The samples stay in the record for diagnosis, but a cell whose output drifted has no ratio.
    if (!result.deterministic) return finish({ ...result, status: 'nondeterministic' }, arms)
    result.comparisons = (config.comparisons || []).map(({ name, of: [firstKey, secondKey] }) => {
      const first = arms.find((arm) => arm.key === firstKey)
      const second = arms.find((arm) => arm.key === secondKey)
      const paired = first.sampleMs.map((value, index) =>
        (value / first.iterationsPerSample) / (second.sampleMs[index] / second.iterationsPerSample))
      return {
        name,
        of: `${firstKey}/${secondKey}`,
        p50: first.perCallMs.p50 / second.perCallMs.p50,
        p95: first.perCallMs.p95 / second.perCallMs.p95,
        p95IsMax: first.perCallMs.p95IsMax || second.perCallMs.p95IsMax,
        min: first.perCallMs.min / second.perCallMs.min,
        paired: summarize(paired),
      }
    })
    // The A/A control must be plausible: two instances of one artifact in one process or page
    // cannot honestly differ by 2x. Outside `aaRange` the cell has no ratio (`aa-out-of-range`):
    // the instances interfere (a cache shared through the realm, a warm-up asymmetry) or the run
    // was too noisy to read.
    const aaRange = Array.isArray(config.aaRange) && config.aaRange.length === 2 ? config.aaRange : [0.85, 1.18]
    result.aaRange = aaRange
    const aa = result.comparisons.find(comparison => comparison.name.endsWith('A/A') &&
      !(comparison.p50 >= aaRange[0] && comparison.p50 <= aaRange[1]))
    if (aa) {
      result.status = 'aa-out-of-range'
      result.aaOutOfRange = { name: aa.name, p50: aa.p50, range: aaRange }
      delete result.comparisons
    }
  } catch (error) {
    result.status = 'error'
    result.error = errorRecord(error)
  }
  return finish(result, arms)
}

function finish(result, arms) {
  for (const arm of arms) delete arm.run
  result.sink = sinkValue
  return result
}
