import assert from 'node:assert/strict'

export function verifyReport(expected, { status, stdout, stderr, error }) {
  if (error) throw error
  assert.equal(status, 1, 'expected a differential failure')
  const names = Object.keys(expected).sort()
  const failed = names.filter(name => expected[name])
  const passed = names.length - failed.length
  const results = stdout.match(/^test (?!result:).*$/gm) ?? []
  assert.deepEqual(results.sort(), names.map(name => `test ${name} ... ${expected[name] ? 'FAILED' : 'ok'}`))
  assert.ok(stdout.includes(`test result: FAILED. ${passed} passed; ${failed.length} failed; 0 ignored; 0 measured; 0 filtered out;`))

  const reports = [...stdout.matchAll(/^---- (\w+) stdout ----\r?\n([\s\S]*?)(?=^---- |^failures:)/gm)]
  assert.deepEqual(reports.map(([, name]) => name).sort(), failed)
  for (const [, name, message] of reports) {
    assert.ok(message.includes(expected[name]), `unexpected failure in ${name}`)
  }

  const lines = stderr.trimEnd().split(/\r?\n/)
  const firstError = lines.findIndex(line => line.startsWith('error'))
  assert.deepEqual(lines.slice(firstError), [
    `error: differential check FAILED (${failed.length + 1} mismatch(es)):`,
    ...failed.map(name => `  open_bugs::${name}: native=ok vs mires=FAILED`),
    '  exit status mismatch: native_ok=true vs mires_ok=false',
  ])
  return { failed: failed.length, passed }
}
