export const phases = ['evaluate', 'load', 'getImmediate', 'hashLazy', 'total']

export function validateMetrics(metrics) {
  if (phases.some(k => !Number.isFinite(metrics?.[k]) || metrics[k] < 0) ||
      !(metrics.total > 0) ||
      Math.abs(metrics.evaluate + metrics.load + metrics.getImmediate + metrics.hashLazy - metrics.total) > 1e-6) {
    throw Error('Missing or inconsistent browser timing metrics')
  }
}

export function validatePairs({ records, scenarios, runs }) {
  if (!Number.isSafeInteger(runs) || runs < 2 || runs % 2 ||
      !Array.isArray(scenarios) || !scenarios.length || new Set(scenarios).size !== scenarios.length ||
      records.length !== 2 * scenarios.length * runs) throw Error('Incomplete browser timing run')
  let index = 0
  for (const scenario of scenarios) {
    for (let round = 0; round < runs; round++) {
      for (const implementation of round % 2 ? ['boundary', 'upstream'] : ['upstream', 'boundary']) {
        const record = records[index++]
        if (record.scenario !== scenario || record.round !== round || record.implementation !== implementation) {
          throw Error('Invalid browser timing pair')
        }
        validateMetrics(record.metrics)
      }
    }
  }
}

export function comparisonConditions(receipts) {
  const conditions = receipts.map(({ browser, runs, warmups, scenarios, runId }) => {
    if (!browser?.name || !browser.version || !runId || !Number.isSafeInteger(warmups) || warmups < 0) {
      throw Error('Missing browser timing conditions')
    }
    return { runId, browser: browser.name, version: browser.version, platform: browser.platform, runs, warmups, scenarios }
  })
  if (new Set(conditions.map(c => c.browser)).size !== conditions.length) throw Error('Duplicate browser observations')
  if (new Set(conditions.map(c => c.runId)).size !== 1) throw Error('Mixed browser timing runs')
  return conditions.sort((a, b) => a.browser.localeCompare(b.browser))
}
