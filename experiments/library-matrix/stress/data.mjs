import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'
import { repositoryRoot } from '../tools/lib/registry.mjs'

export const revision = '7279c76ef71d45504d7cfea00ee054f852ca0fbf'
const repo = resolve(process.env.ZED_REPO || resolve(repositoryRoot, '../zed'))
const git = (...args) => execFileSync('git', ['--no-replace-objects', '-C', repo, ...args], {
  encoding: 'utf8', maxBuffer: 64 * 1024 * 1024,
})
const show = (ref, file) => git('cat-file', 'blob', ref + ':' + file)
const editor = 'crates/editor/src/editor_tests.rs'
const workspace = 'crates/workspace/src/workspace.rs'

function diff(path, steps, op) {
  const from = git('rev-parse', revision + '~' + steps).trim()
  const before = show(from, path)
  const after = show(revision, path)
  const [added, removed] = git('diff', '--no-ext-diff', '--no-textconv', '--numstat', from, revision, '--', path).split('\t')
  return {
    input: { op, before, after, oldFileName: path, newFileName: path },
    scope: { path, from, lines: after.split('\n').length - 1, added: +added, removed: +removed },
  }
}

function controlled(block, round) {
  const lines = 40000
  const changed = 400
  const start = (round * 97 + 7003) % (lines - changed)
  const before = Array.from({ length: lines }, (_, i) => `let total_${i} = price * ${i + round};\n`)
  const after = before.slice()
  for (let j = 0; j < changed; j++) {
    const index = block ? start + j : (start + j * (lines / changed)) % lines
    after[index] = before[index].replace('price', 'gross')
  }
  return {
    input: { op: 'diffLines', before: before.join(''), after: after.join('') },
    scope: { lines, changed, layout: block ? 'block' : 'scattered' },
  }
}

let history
function records(count) {
  if (!history) {
    const log = git('log', '--no-show-signature', '--first-parent', '-20000', '--format=%H%x00%ct%x00%s', revision)
    history = log.trimEnd().split('\n').map(line => {
      const [id, time, title] = line.split('\0')
      const area = title.match(/^([a-zA-Z_]+):/)?.[1]?.toLowerCase() ?? 'other'
      return { id, time: +time, title, area, length: title.length }
    })
    if (history.length !== 20000 || history.some(row => !row.id || !row.title || !row.time)) throw Error('Need full first-parent Zed history')
  }
  return history.slice(0, count)
}

const searches = {
  exact: ['language server', 'terminal panel', 'editor selection', 'workspace project', 'git diff', 'file search', 'project panel', 'agent thread'],
  prefix: ['integrat', 'diagnos', 'complet', 'collab', 'configur', 'worksp', 'highli', 'teleme'],
  fuzzy: ['edtor', 'termnal', 'dignostics', 'langage', 'projct', 'workspce', 'selction', 'completon'],
}
function search(count, mode) {
  const documents = records(count).map(({ title }, i) => ({ id: i, title }))
  const options = { fields: ['title'] }
  const opts = { exact: { combineWith: 'AND' }, prefix: { prefix: true }, fuzzy: { fuzzy: 1 } }
  const queries = searches[mode]?.map(text => [text, opts[mode]]) ?? []
  return { input: { options, documents, queries }, scope: { count, mode, queries: queries.length } }
}

function query(count, sort) {
  const areas = ['editor', 'git', 'agent', 'terminal', 'workspace', 'project', 'vim', 'language']
  const expressions = sort ? [
    'sort_by(@, &length)[-100:].{id:id, title:title}',
    'sort_by(@, &title)[:200].{component:area, id:id}',
    'sort_by(@, &area)[-500:].title',
  ] : areas.flatMap(area => [
    `[?area=='${area}'].{id:id, title:title}`,
    `length([?contains(title, '${area}')])`,
    `[?area=='${area}' && length > \`50\`].id`,
  ])
  const queries = expressions.map(expression => ({ op: 'search', expression }))
  return { input: { data: records(count), queries }, scope: { count, queries: queries.length } }
}

export const tasks = {
  'diff-editor': ['diff', () => diff(editor, 100, 'diffLines')],
  'diff-workspace': ['diff', () => diff(workspace, 500, 'diffLines')],
  'patch-editor': ['diff', () => diff(editor, 500, 'createTwoFilesPatch')],
  'diff-block': ['diff', i => controlled(true, i)],
  'diff-scattered': ['diff', i => controlled(false, i)],
  'index-5k': ['minisearch', () => search(5000, 'index')],
  'index-20k': ['minisearch', () => search(20000, 'index')],
  'exact-5k': ['minisearch', () => search(5000, 'exact')],
  'exact-20k': ['minisearch', () => search(20000, 'exact')],
  'prefix-20k': ['minisearch', () => search(20000, 'prefix')],
  'fuzzy-20k': ['minisearch', () => search(20000, 'fuzzy')],
  'filter-5k': ['jmespath', () => query(5000, false)],
  'filter-20k': ['jmespath', () => query(20000, false)],
  'sort-20k': ['jmespath', () => query(20000, true)],
  'treemap': ['d3-hierarchy', () => {
    const items = git('ls-tree', '-rlz', revision).split('\0').filter(Boolean)
    const rows = items.map(item => {
      const [meta, path] = item.split('\t')
      const bytes = Number(meta.trim().split(/\s+/).at(-1))
      return { id: path, value: Number.isFinite(bytes) ? bytes : 0 }
    })
    return { input: { op: 'treemap', source: 'path', rows, width: 1920, height: 1080, padding: 1,
      tile: 'squarify', sort: true, round: true }, scope: { files: rows.length } }
  }],
  'lz-settings': ['lz-string', () => {
    const path = 'docs/src/reference/all-settings.md'
    const text = show(revision, path)
    return { input: text, scope: { path, bytes: Buffer.byteLength(text) } }
  }],
  'markdown': ['marked', () => {
    const path = 'docs/src/reference/all-settings.md'
    const markdown = show(revision, path)
    return { input: { op: 'parse', markdown }, scope: { path, bytes: Buffer.byteLength(markdown) } }
  }],
  'deflate': ['fflate', () => {
    const text = show(revision, editor)
    return { input: { op: 'deflateSync', data: { text }, options: { level: 6 } }, scope: { path: editor, bytes: Buffer.byteLength(text) } }
  }],
}
