import assert from 'node:assert/strict'
import { getLineInfo, parse } from 'acorn'

export const fields = {
  dagre: ['OrderedMap.index'],
  'tanstack-virtual': ['item_size_cache'],
  'react-flow': ['OrderedMap.index', 'change_map', 'node_listeners', 'edge_listeners', 'handle_listeners'],
}

function visitModule(source, visit) {
  function walk(node, parent) {
    if (!node?.type) return
    visit(node, parent)
    for (const child of Object.values(node)) {
      if (Array.isArray(child)) child.forEach(item => walk(item, node))
      else if (child?.type) walk(child, node)
    }
  }
  walk(parse(source, { ecmaVersion: 'latest', sourceType: 'module' }))
}

// This closure lives inside each diagnostic module. Only objects assigned to a Rust
// map field count, excluding other Maps in React, the runtime and memoization code.
function probe() {
  const tracked = new WeakMap()
  const roles = {}
  const rustFields = ['ctrl', 'slots', 'hashes', 'keys', 'vals', 'tombstones', 'hash_builder']
  // The runtime's T1 integer map keeps control bytes in c and keys in k.
  const integerFields = ['c', 'k', 'v', 'm', 'size', 'tomb', 's']
  function capture(role, input) {
    const map = role === 'OrderedMap.index' || role === 'change_map' ? input : input.value
    const storage = map instanceof Map ? 'Map' :
      rustFields.every(key => Object.hasOwn(map, key)) ? 'mires-std' :
      integerFields.every(key => Object.hasOwn(map, key)) && map.c instanceof Uint8Array ? 'T1' : 'unrecognized'
    const stats = roles[role] ??= { storage, assignments: 0, objects: 0, accesses: {} }
    if (storage !== stats.storage || storage === 'unrecognized') throw Error('Unexpected map shape in ' + role)
    stats.assignments++
    if (!tracked.has(map)) {
      tracked.set(map, stats)
      stats.objects++
    }
    return input
  }
  function receiver(key, target) {
    const stats = tracked.get(target)
    if (stats) stats.accesses[key] = (stats.accesses[key] ?? 0) + 1
    return target
  }
  return { roles, capture, receiver }
}

// Wrap the receiver, preserving method binding, evaluation order and object identity.
// A control-buffer access and a Map method call are different operations. These
// counts identify which representation is active. They use different units.
export function instrument(source, roles) {
  const sites = {}
  const wraps = []
  const methods = new Set(['get', 'set', 'has', 'clear', 'delete'])
  const key = node => node.computed ? node.property.value : node.property.name
  const name = prop => prop.key?.name ?? prop.key?.value
  visitModule(source, node => {
    if (node.type === 'ObjectExpression') {
      const ordered = node.properties.some(prop => name(prop) === 'slots')
      for (const prop of node.properties) {
        const role = ordered && name(prop) === 'index' ? 'OrderedMap.index' : name(prop)
        if (!roles.includes(role)) continue
        const { line, column } = getLineInfo(source, prop.start)
        sites[role] ??= []
        sites[role].push([line, column + 1])
        wraps.push([prop.value, 'capture', role])
      }
    }
    if (node.type === 'MemberExpression' && ['ctrl', 'c', 'k'].includes(key(node))) {
      wraps.push([node.object, 'receiver', key(node)])
    }
    if (node.type === 'CallExpression' && node.callee.type === 'MemberExpression' && methods.has(key(node.callee))) {
      wraps.push([node.callee.object, 'receiver', key(node.callee)])
    }
  })
  assert.ok(!source.includes('__mapEvidence'))
  // AST ranges are nested or disjoint. At a shared start open the outermost wrapper first.
  const insertions = new Map()
  for (const [{ start, end }, fn, key] of wraps.sort(([a], [b]) => a.end - b.end)) {
    // A leading parenthesis here could join a call to the previous statement
    // when the emitted script relies on automatic semicolon insertion.
    const open = '__mapEvidence.' + fn + '(' + JSON.stringify(key) + ',('
    insertions.set(start, open + (insertions.get(start) ?? ''))
    insertions.set(end, (insertions.get(end) ?? '') + '))')
  }
  const parts = ['export const __mapEvidence = (' + probe.toString() + ')();\n']
  let start = 0
  for (const [position, insertion] of [...insertions].sort(([a], [b]) => a - b)) {
    parts.push(source.slice(start, position), insertion)
    start = position
  }
  parts.push(source.slice(start))
  return { code: parts.join(''), sites }
}

// Verify both outputs for every arm. The standard import can itself lower to
// a native Map. In that case changing imports is not a change of storage.
export function verifyMaps(id, bundles) {
  const arms = id === 'dagre' ? ['rust'] : ['rust', 'rust-host']
  assert.equal(bundles.length, arms.length * 2, 'Missing map probes for ' + id)
  const storage = {}
  for (const arm of arms) {
    for (const file of ['index.js', 'index.min.js']) {
      const bundle = bundles.find(b => b.port === arm && b.artifact.path.endsWith('/dist/' + file))
      assert.ok(bundle, 'Missing probe for ' + id + '/' + arm + '/' + file)
      const observed = {}
      for (const role of fields[id]) {
        const stats = bundle.roles[role]
        const label = bundle.artifact.path + ' ' + role
        assert.ok(stats?.assignments > 0 && stats.objects > 0, 'Missing ' + label)
        const { storage, accesses } = stats
        if (id === 'dagre') assert.equal(storage, 'Map', label)
        const active = storage === 'Map' ? accesses.get > 0 :
          storage === 'T1' ? accesses.c > 0 && accesses.k > 0 :
          storage === 'mires-std' && accesses.ctrl > 0
        assert.ok(active, 'Inactive or unknown map in ' + label)
        observed[role] = storage
      }
      storage[arm] ??= observed
      assert.deepEqual(observed, storage[arm], 'Readable and minified storage differ for ' + id + '/' + arm)
    }
  }
  return storage
}

// Terser can compare the length directly or assign it to a local in the
// preceding expression of a comma sequence. Match that exact definition/use
// pair so unrelated comparisons against 16 cannot satisfy the probe.
export function instrumentCollisions(source) {
  const length = node => node?.type === 'MemberExpression' && !node.computed && node.property.name === '$l'
  const comparisons = []
  visitModule(source, (node, parent) => {
    if (node.type !== 'BinaryExpression' || node.operator !== '>=' || node.right.value !== 16) return
    const { left } = node
    if (!length(left)) {
      if (left.type !== 'Identifier' || parent.type !== 'SequenceExpression') return
      const previous = parent.expressions[parent.expressions.indexOf(node) - 1]
      if (previous?.type !== 'AssignmentExpression' || previous.operator !== '=' ||
          previous.left.type !== 'Identifier' || previous.left.name !== left.name || !length(previous.right)) return
    }
    comparisons.push(left)
  })
  assert.equal(comparisons.length, 2, 'Recheck the emitted Immutable collision threshold')
  assert.ok(!source.includes('__observeLength'))
  for (const { start, end } of comparisons.sort((a, b) => b.start - a.start)) {
    source = source.slice(0, start) + '__observeLength(' + source.slice(start, end) + ')' + source.slice(end)
  }
  return 'export const lengths = []; function __observeLength(n) { lengths.push(n); return n }\n' + source
}

// A standalone report can be requested halfway through rebuilding the matrix.
// Never attribute a timing difference to a map replacement using old probes.
export function mapComparison(id, evidence, inputDigest, artifactFor) {
  const proof = evidence?.libraries?.[id]
  if (evidence?.schema !== 2 || evidence.case !== 'bench-small' || proof?.inputDigest !== inputDigest ||
      !proof.importsChanged?.length || !Array.isArray(proof.bundles)) return null
  for (const { port, artifact } of proof.bundles) {
    const current = artifactFor(port, artifact.path.split('/').at(-1))
    if (!current || current.path !== artifact.path || current.sha256 !== artifact.sha256) return null
  }
  const storage = verifyMaps(id, proof.bundles)
  const transitions = new Set()
  let changed = 0
  for (const role of fields[id]) {
    const before = storage.rust[role]
    const after = storage['rust-host'][role]
    transitions.add(before + ' → ' + after)
    if (before !== after) changed++
  }
  const summary = [...transitions].join(', ') + ' (' + changed + '/' + fields[id].length + ' changed)'
  return { changed, summary }
}
