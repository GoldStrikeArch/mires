// cargo-mires uses the same exit status for a differential mismatch and a broken build.
import { verifyReport } from './open-report.mjs'
import { spawnSync } from 'node:child_process'

const [profile, compiler, ...args] = process.argv.slice(2)
const release = profile !== 'dev'
const capacity = [
  'map_reserve', 'map_with_capacity', 'set_with_capacity', 'vec_box_reserve',
  'vec_option_from_elem', 'vec_option_resize', 'vec_rc_collect', 'vec_rc_reserve_exact',
  'vec_rc_with_capacity', 'vec_string_with_capacity', 'vec_tuple_reserve',
  'vec_tuple_with_capacity', 'vec_u64_resize',
]
// A null diagnostic requires a passing control in this profile.
const expected = {
  byte_array_btree_key: release ? 'this buffer holds no [E; 4] elements' : null,
  byte_array_sort: release ? null : 'wrong count for key',
  first_field_address: 'assertion failed: std::ptr::addr_eq',
}
for (const name of capacity) expected[name] = release ? 'runtime error: capacity overflow' : null

const result = spawnSync(compiler, args, { encoding: 'utf8' })
try {
  const { failed, passed } = verifyReport(expected, result)
  console.log(`${profile}: reproduced ${failed} expected failures, ${passed} control${passed === 1 ? '' : 's'} passed`)
} catch (failure) {
  if (result.stdout) process.stderr.write(result.stdout)
  if (result.stderr) process.stderr.write(result.stderr)
  throw failure
}
