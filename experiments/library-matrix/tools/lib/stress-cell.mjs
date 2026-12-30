// One arm of the stress suite in a fresh process or page. Browser-safe: no Node imports.
//
// `inputs` are different seeds of one case, so no call repeats another's work. Every arm of a case
// makes the same number of `cycles` over them, so all get the same warm-up. Every call gets its own
// copy, made before the timer starts; every output is hashed after it stops.
import { canonicalText, digestText } from './canonical.mjs'

export async function runStress({ moduleUrl, inputs, form, budgetMs, cycles = 1 }, { heartbeat }) {
  // Include module initialisation separately. Some ports build tables lazily,
  // while the reference builds them during import.
  const beforeImport = performance.now()
  const { run } = await import(moduleUrl)
  const importMs = performance.now() - beforeImport
  const rows = inputs.map(() => ({ ms: [], hash: null, bytes: 0 }))
  const started = performance.now()
  let first = null
  for (let call = 0; call < inputs.length * cycles; call++) {
    const index = call % inputs.length
    if (performance.now() - started > budgetMs) return { status: 'budget', rows, first }
    heartbeat(`call ${call}`)
    const input = structuredClone(inputs[index])
    const start = performance.now()
    let output = run(input)
    if (typeof output?.then === 'function') output = await output
    const elapsed = performance.now() - start
    const row = rows[index]
    const text = canonicalText(output, form)
    const hash = await digestText(text)
    if (row.hash !== null && row.hash !== hash) return { status: 'unstable', error: { message: `call ${call}: input ${index} gave another output than before` } }
    row.hash = hash
    row.bytes = text.length
    // The first call of a process carries JIT warm-up. It is reported apart from the others.
    if (call === 0) first = elapsed
    else row.ms.push(elapsed)
  }
  return { status: 'ok', rows, first, importMs }
}
