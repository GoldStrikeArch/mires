#!/usr/bin/env node
//
// Structural AST/brace-block-aware delta-debugging shrinker for Rust fuzz repros.
//
// Usage:
//   node scripts/fuzz/shrink.mjs <input.rs> <output.rs> --cmd "<predicate_cmd>" [options]
//
// Predicate contract:
//   The command string has `{file}` replaced with the candidate `.rs` path (or appended if `{file}`
//   is absent). Exit code 0 means "interesting / bug still reproduces"; any non-zero exit code
//   (including compile error or agreement) means "not interesting".
//
// Options:
//   --cmd <command>          Authoritative predicate command (required unless --fast-cmd + --verify-cmd)
//   --fast-cmd <command>     Fast predicate for `--shrink-opt-diff` (e.g. dev vs release-speed without LLVM)
//   --verify-cmd <command>   Oracle verification predicate run once at the end of `--fast-cmd` shrinking
//   --budget <N>             Maximum predicate evaluations (default: 150)
//   --work-dir <dir>         Temporary directory for candidate files (default: beside output)
//   --quiet                  Suppress progress logs
//   --json                   Print machine-readable JSON summary to stdout
//
// Phases:
//   Phase 1: Coarse `ddmin` over top-level Rust items (`fn`, `struct`, `enum`, `impl`, `trait`,
//            `mod`, `use`, `static`, `const`, `type`) followed by `ddmin` over balanced `{ ... }`
//            blocks and `;`-terminated statements inside every function body (and recursively
//            inside compound blocks).
//   Phase 2: Structural & expression simplification — unwrapping bare blocks, collapsing
//            `if cond { a } else { b }` -> `a` or `b`, loop unwrapping and trip-count reduction,
//            `black_box(x)` stripping, and final line-level `ddmin` cleanup.

import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { spawnSync } from 'node:child_process'

// ============================================================================
// CLI Argument Parsing
// ============================================================================

const argv = process.argv.slice(2)
if (argv.length < 2 || argv.includes('-h') || argv.includes('--help')) {
  console.error(
    'usage: shrink.mjs <input.rs> <output.rs> --cmd "<cmd>" [--fast-cmd "<cmd>" --verify-cmd "<cmd>"] [--budget N] [--work-dir dir] [--quiet] [--json]'
  )
  process.exit(argv.includes('-h') || argv.includes('--help') ? 0 : 2)
}

const inputPath = argv[0]
const outputPath = argv[1]
let cmdTemplate = null
let fastCmdTemplate = null
let verifyCmdTemplate = null
let budget = 150
let workDir = null
let quiet = false
let jsonOut = false

for (let i = 2; i < argv.length; i += 1) {
  const a = argv[i]
  if (a === '--cmd') {
    cmdTemplate = argv[++i] ?? null
  } else if (a === '--fast-cmd') {
    fastCmdTemplate = argv[++i] ?? null
  } else if (a === '--verify-cmd') {
    verifyCmdTemplate = argv[++i] ?? null
  } else if (a === '--budget') {
    budget = Number(argv[++i])
  } else if (a === '--work-dir') {
    workDir = argv[++i] ?? null
  } else if (a === '--quiet') {
    quiet = true
  } else if (a === '--json') {
    jsonOut = true
  } else {
    console.error(`shrink.mjs: unknown option: ${a}`)
    process.exit(2)
  }
}

if (!fastCmdTemplate && !cmdTemplate) {
  console.error('shrink.mjs: requires --cmd or --fast-cmd')
  process.exit(2)
}
if (!Number.isInteger(budget) || budget < 1) {
  console.error(`shrink.mjs: --budget must be a positive integer, got: ${budget}`)
  process.exit(2)
}

const activeCmd = fastCmdTemplate ?? cmdTemplate
const finalVerifyCmd = fastCmdTemplate ? (verifyCmdTemplate ?? cmdTemplate) : null

const initialSrc = fs.readFileSync(inputPath, 'utf8')
const initialLines = countLines(initialSrc)

const resolvedWork = workDir ?? path.join(path.dirname(path.resolve(outputPath)), `.shrink-work-${process.pid}`)
fs.mkdirSync(resolvedWork, { recursive: true })
const candidatePath = path.join(resolvedWork, 'candidate.rs')

function countLines(text) {
  if (!text) return 0
  let n = 1
  for (let i = 0; i < text.length; i += 1) {
    if (text.charCodeAt(i) === 10) n += 1
  }
  return text.endsWith('\n') ? n - 1 : n
}

function sha1(text) {
  return crypto.createHash('sha1').update(text).digest('hex')
}

function runPredicate(template, srcText) {
  fs.writeFileSync(candidatePath, srcText, 'utf8')
  const quoted = `'${candidatePath.replace(/'/g, `'\\''`)}'`
  const cmd = template.includes('{file}') ? template.replaceAll('{file}', quoted) : `${template} ${quoted}`
  const res = spawnSync('bash', ['-c', cmd], { stdio: 'ignore' })
  return res.status === 0
}

// ============================================================================
// Rust-Aware Scanner (Comments, Strings, Raw Strings, Chars, Balanced Delims)
// ============================================================================

/**
 * Scans Rust source into spans of non-trivia structure while tracking comments, strings, raw
 * strings, and char literals so `{`, `}`, `(`, `)`, `[`, `]`, `;` are never misread.
 */
function scanRust(src) {
  const len = src.length
  const tokens = [] // { kind: 'brace_open'|'brace_close'|'paren_open'|'paren_close'|'bracket_open'|'bracket_close'|'semi'|'ident'|'attr', start, end, text }
  let i = 0

  while (i < len) {
    const ch = src[i]
    const next = i + 1 < len ? src[i + 1] : ''

    // Line comment
    if (ch === '/' && next === '/') {
      i += 2
      while (i < len && src[i] !== '\n') i += 1
      continue
    }

    // Nested block comment
    if (ch === '/' && next === '*') {
      let depth = 1
      i += 2
      while (i < len && depth > 0) {
        if (src[i] === '/' && src[i + 1] === '*') {
          depth += 1
          i += 2
        } else if (src[i] === '*' && src[i + 1] === '/') {
          depth -= 1
          i += 2
        } else {
          i += 1
        }
      }
      continue
    }

    // Raw string: r"...", r#"..."#, br"...", br#"..."#
    if (
      (ch === 'r' || (ch === 'b' && next === 'r')) &&
      (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1]))
    ) {
      let j = ch === 'b' ? i + 2 : i + 1
      let hashes = 0
      while (j < len && src[j] === '#') {
        hashes += 1
        j += 1
      }
      if (j < len && src[j] === '"') {
        j += 1
        while (j < len) {
          if (src[j] === '"') {
            let k = 0
            while (k < hashes && j + 1 + k < len && src[j + 1 + k] === '#') k += 1
            if (k === hashes) {
              j += 1 + hashes
              break
            }
          }
          j += 1
        }
        i = j
        continue
      }
    }

    // Regular or byte string literal
    if (ch === '"' || (ch === 'b' && next === '"' && (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1])))) {
      i = ch === 'b' ? i + 2 : i + 1
      while (i < len) {
        if (src[i] === '\\') {
          i += 2
        } else if (src[i] === '"') {
          i += 1
          break
        } else {
          i += 1
        }
      }
      continue
    }

    // Char literal vs lifetime/label `'a`
    if (ch === "'") {
      if (i + 1 < len && src[i + 1] === '\\') {
        i += 2
        while (i < len && src[i] !== "'") {
          if (src[i] === '\\') i += 2
          else i += 1
        }
        if (i < len) i += 1
        continue
      }
      if (i + 2 < len && src[i + 2] === "'") {
        i += 3
        continue
      }
      // Lifetime / label: consume identifier after `'`
      i += 1
      while (i < len && /[A-Za-z0-9_]/.test(src[i])) i += 1
      continue
    }

    if (ch === '{') {
      tokens.push({ kind: 'brace_open', start: i, end: i + 1 })
      i += 1
    } else if (ch === '}') {
      tokens.push({ kind: 'brace_close', start: i, end: i + 1 })
      i += 1
    } else if (ch === '(') {
      tokens.push({ kind: 'paren_open', start: i, end: i + 1 })
      i += 1
    } else if (ch === ')') {
      tokens.push({ kind: 'paren_close', start: i, end: i + 1 })
      i += 1
    } else if (ch === '[') {
      tokens.push({ kind: 'bracket_open', start: i, end: i + 1 })
      i += 1
    } else if (ch === ']') {
      tokens.push({ kind: 'bracket_close', start: i, end: i + 1 })
      i += 1
    } else if (ch === ';') {
      tokens.push({ kind: 'semi', start: i, end: i + 1 })
      i += 1
    } else if (ch === '#' && (next === '[' || (next === '!' && src[i + 2] === '['))) {
      const start = i
      const isInner = next === '!'
      i += isInner ? 3 : 2
      let bDepth = 1
      while (i < len && bDepth > 0) {
        if (src[i] === '[') bDepth += 1
        else if (src[i] === ']') bDepth -= 1
        else if (src[i] === '"') {
          i += 1
          while (i < len && src[i] !== '"') {
            if (src[i] === '\\') i += 2
            else i += 1
          }
        }
        i += 1
      }
      tokens.push({ kind: isInner ? 'inner_attr' : 'outer_attr', start, end: i })
    } else if (/[A-Za-z_]/.test(ch)) {
      const start = i
      while (i < len && /[A-Za-z0-9_]/.test(src[i])) i += 1
      tokens.push({ kind: 'ident', start, end: i, text: src.slice(start, i) })
    } else {
      i += 1
    }
  }

  return tokens
}

/**
 * Matches every `{` token index with its closing `}` token index.
 */
function buildBraceMap(tokens) {
  const stack = []
  const openToClose = new Map()
  for (let idx = 0; idx < tokens.length; idx += 1) {
    const tk = tokens[idx]
    if (tk.kind === 'brace_open') {
      stack.push(idx)
    } else if (tk.kind === 'brace_close' && stack.length > 0) {
      const openIdx = stack.pop()
      openToClose.set(openIdx, idx)
    }
  }
  return openToClose
}

/**
 * Splits a Rust source file into top-level segments (inner attrs, comments/header, and top-level
 * items like `fn`, `struct`, `enum`, `impl`, `trait`, `mod`, `use`, `static`, `const`, `type`,
 * `extern`). Each returned span `{ start, end, removable, header }` covers exact byte offsets.
 */
function parseTopLevelItems(src) {
  const tokens = scanRust(src)
  const braceMap = buildBraceMap(tokens)
  const items = []
  let idx = 0
  let cursor = 0

  while (idx < tokens.length) {
    const tk = tokens[idx]

    // Keep crate-level `#![...]` attributes intact as non-removable preamble items.
    if (tk.kind === 'inner_attr') {
      let end = tk.end
      while (end < src.length && (src[end] === ' ' || src[end] === '\t' || src[end] === '\r' || src[end] === '\n')) {
        end += 1
      }
      items.push({ start: cursor, end, removable: false, kind: 'inner_attr' })
      cursor = end
      idx += 1
      continue
    }

    const itemStart = cursor
    // Consume leading outer attributes `#[...]` belonging to this item.
    let attrIdx = idx
    while (attrIdx < tokens.length && tokens[attrIdx].kind === 'outer_attr') {
      attrIdx += 1
    }

    // Walk forward at depth 0 until we finish the item (`;` or matching `}`).
    let pDepth = 0
    let bDepth = 0
    let cur = attrIdx
    let itemEnd = src.length
    let foundEnd = false

    while (cur < tokens.length) {
      const t = tokens[cur]
      if (t.kind === 'paren_open') pDepth += 1
      else if (t.kind === 'paren_close') pDepth = Math.max(0, pDepth - 1)
      else if (t.kind === 'bracket_open') bDepth += 1
      else if (t.kind === 'bracket_close') bDepth = Math.max(0, bDepth - 1)
      else if (pDepth === 0 && bDepth === 0 && t.kind === 'brace_open') {
        const closeIdx = braceMap.get(cur)
        if (closeIdx !== undefined) {
          cur = closeIdx + 1
          // Some items (`let`/macros) or `struct Foo { ... }` may end at `}`; consume optional `;`.
          if (cur < tokens.length && tokens[cur].kind === 'semi') {
            itemEnd = tokens[cur].end
            cur += 1
          } else {
            itemEnd = tokens[closeIdx].end
          }
          foundEnd = true
          break
        }
      } else if (pDepth === 0 && bDepth === 0 && t.kind === 'semi') {
        itemEnd = t.end
        cur += 1
        foundEnd = true
        break
      }
      cur += 1
    }

    if (!foundEnd) {
      items.push({ start: itemStart, end: src.length, removable: false, kind: 'tail' })
      break
    }

    // Include trailing newline(s) for clean deletion.
    while (itemEnd < src.length && (src[itemEnd] === ' ' || src[itemEnd] === '\t')) itemEnd += 1
    if (itemEnd < src.length && src[itemEnd] === '\n') itemEnd += 1

    const slice = src.slice(itemStart, itemEnd)
    const isProtected =
      /\bfn\s+(rust_entry|main|panic)\b/.test(slice) ||
      /\bextern\s+"C/.test(slice)

    items.push({
      start: itemStart,
      end: itemEnd,
      removable: !isProtected,
      kind: 'item',
    })
    cursor = itemEnd
    idx = cur
  }

  return items
}

/**
 * Finds all function body `{ ... }` inner spans `(openPos + 1, closePos)` in `src`, ordered with
 * `rust_entry` / `main` first (since they typically contain the largest reducible driver code).
 */
function findFunctionBodies(src) {
  const tokens = scanRust(src)
  const braceMap = buildBraceMap(tokens)
  const hasRustEntry = /\bfn\s+rust_entry\b/.test(src)
  const bodies = []

  for (let i = 0; i < tokens.length; i += 1) {
    if (tokens[i].kind === 'ident' && tokens[i].text === 'fn') {
      const fnName = tokens[i + 1]?.kind === 'ident' ? tokens[i + 1].text : ''
      // When `rust_entry` is the shared entrypoint, `fn main() { rust_entry(); }` is the native
      // oracle wrapper — never shrink or empty `main()`'s body!
      if (hasRustEntry && fnName === 'main') continue
      // Scan forward for the function body's `{` (not inside `(...)` or `[...]`, stopping at `;`).
      let pDepth = 0
      let bDepth = 0
      for (let j = i + 1; j < tokens.length; j += 1) {
        const t = tokens[j]
        if (t.kind === 'paren_open') pDepth += 1
        else if (t.kind === 'paren_close') pDepth = Math.max(0, pDepth - 1)
        else if (t.kind === 'bracket_open') bDepth += 1
        else if (t.kind === 'bracket_close') bDepth = Math.max(0, bDepth - 1)
        else if (pDepth === 0 && bDepth === 0) {
          if (t.kind === 'semi') break
          if (t.kind === 'brace_open') {
            const closeIdx = braceMap.get(j)
            if (closeIdx !== undefined) {
              bodies.push({
                name: fnName,
                innerStart: t.end,
                innerEnd: tokens[closeIdx].start,
                priority: fnName === 'rust_entry' || fnName === 'main' ? 0 : 1,
              })
            }
            break
          }
        }
      }
    }
  }

  bodies.sort((a, b) => a.priority - b.priority || (b.innerEnd - b.innerStart) - (a.innerEnd - a.innerStart))
  return bodies
}

/**
 * Splits the interior text of a Rust block `{ ... }` into top-level statements (`;`-terminated
 * statements and balanced `{ ... }` compound statements like `if/else`, `match`, `for`, `while`,
 * `loop`, bare blocks). Any trailing value expression without `;` is marked `removable: false`
 * if the enclosing block might need a return value, though we still try simplifying it later.
 */
function parseBlockStatements(blockSrc) {
  const tokens = scanRust(blockSrc)
  const braceMap = buildBraceMap(tokens)
  const stmts = []
  let idx = 0
  let cursor = 0

  while (idx < tokens.length) {
    const stmtStart = cursor
    let pDepth = 0
    let bDepth = 0
    let cur = idx
    let stmtEnd = null
    let isLetStmt = false

    // Detect `let` statements (which ALWAYS end at `;`, even when RHS has `{ ... }` blocks!).
    if (tokens[cur].kind === 'ident' && (tokens[cur].text === 'let' || tokens[cur].text === 'return' || tokens[cur].text === 'const' || tokens[cur].text === 'static' || tokens[cur].text === 'use')) {
      isLetStmt = true
    }

    while (cur < tokens.length) {
      const t = tokens[cur]
      if (t.kind === 'paren_open') pDepth += 1
      else if (t.kind === 'paren_close') pDepth = Math.max(0, pDepth - 1)
      else if (t.kind === 'bracket_open') bDepth += 1
      else if (t.kind === 'bracket_close') bDepth = Math.max(0, bDepth - 1)
      else if (pDepth === 0 && bDepth === 0 && t.kind === 'brace_open') {
        const closeIdx = braceMap.get(cur)
        if (closeIdx === undefined) {
          cur += 1
          continue
        }
        cur = closeIdx + 1
        if (isLetStmt) {
          // Keep scanning until the `;` that terminates `let x = { ... };`.
          continue
        }
        // Handle `if ... { ... } else if ... { ... } else { ... }` chains as ONE statement!
        if (cur < tokens.length && tokens[cur].kind === 'ident' && tokens[cur].text === 'else') {
          cur += 1
          continue
        }
        // If followed by `.` or binary op or `;`, keep going or absorb `;`.
        if (cur < tokens.length && tokens[cur].kind === 'semi') {
          stmtEnd = tokens[cur].end
          cur += 1
        } else {
          // Check if next non-whitespace char starts a continuation (`.`, `+`, etc.)
          let peek = tokens[closeIdx].end
          while (peek < blockSrc.length && /\s/.test(blockSrc[peek])) peek += 1
          if (peek < blockSrc.length && '.+-*/%&|^=<>?:'.includes(blockSrc[peek])) {
            continue
          }
          stmtEnd = tokens[closeIdx].end
        }
        break
      } else if (pDepth === 0 && bDepth === 0 && t.kind === 'semi') {
        stmtEnd = t.end
        cur += 1
        break
      }
      cur += 1
    }

    if (stmtEnd === null) {
      // Trailing expression without semicolon (e.g. function return expression).
      stmts.push({ start: stmtStart, end: blockSrc.length, removable: false, isTailExpr: true })
      cursor = blockSrc.length
      break
    }

    while (stmtEnd < blockSrc.length && (blockSrc[stmtEnd] === ' ' || blockSrc[stmtEnd] === '\t')) stmtEnd += 1
    if (stmtEnd < blockSrc.length && blockSrc[stmtEnd] === '\n') stmtEnd += 1

    stmts.push({ start: stmtStart, end: stmtEnd, removable: true, isTailExpr: false })
    cursor = stmtEnd
    idx = cur
  }

  return stmts
}

// ============================================================================
// Delta-Debugging Core Engine (with Caching, Checkpoints & Budget)
// ============================================================================

class Shrinker {
  constructor(src) {
    this.best = src
    this.evals = 0
    this.cacheHits = 0
    this.cache = new Map()
    this.checkpoints = [src]
    this.phaseStats = {}
  }

  budgetLeft() {
    return this.evals < budget
  }

  test(candidate, phaseName) {
    if (candidate === this.best) return false
    if (!this.budgetLeft()) return false
    const key = sha1(candidate)
    if (this.cache.has(key)) {
      this.cacheHits += 1
      return this.cache.get(key)
    }
    this.evals += 1
    const ok = runPredicate(activeCmd, candidate)
    this.cache.set(key, ok)
    if (ok) {
      this.best = candidate
      this.checkpoints.push(candidate)
      this.phaseStats[phaseName] = (this.phaseStats[phaseName] ?? 0) + 1
      if (!quiet && !jsonOut) {
        process.stderr.write(
          `[shrink] ${phaseName}: accepted -> ${countLines(candidate)} lines (${candidate.length} bytes) [step ${this.evals}/${budget}]\n`
        )
      }
    }
    return ok
  }

  /**
   * Classic Zeller `ddmin` over an indexed list of removable units.
   * `rebuild(keptIndexSet)` constructs the candidate source string.
   */
  ddmin(unitIndices, rebuild, phaseName) {
    let active = unitIndices.slice()
    if (active.length === 0) return

    // Fast path: try dropping ALL removable units in 1 step (huge win for dead top-level items!).
    if (this.budgetLeft()) {
      const emptyCand = rebuild(new Set())
      if (emptyCand.length < this.best.length && this.test(emptyCand, phaseName)) {
        return
      }
    }

    let n = 2

    while (active.length >= 1 && this.budgetLeft()) {
      const chunkSize = Math.max(1, Math.ceil(active.length / n))
      const chunks = []
      for (let i = 0; i < active.length; i += chunkSize) {
        chunks.push(active.slice(i, i + chunkSize))
      }

      let reduced = false

      // 1. Try keeping only a single chunk (when >= 2 chunks) — fastest drop for large files!
      if (chunks.length >= 2) {
        for (const chunk of chunks) {
          if (!this.budgetLeft()) return
          const cand = rebuild(new Set(chunk))
          if (cand.length < this.best.length && this.test(cand, phaseName)) {
            active = chunk
            n = 2
            reduced = true
            break
          }
        }
        if (reduced) continue
      }

      // 2. Try removing each chunk (complement)
      for (let ci = chunks.length - 1; ci >= 0; ci -= 1) {
        if (!this.budgetLeft()) return
        const dropSet = new Set(chunks[ci])
        const nextActive = active.filter((x) => !dropSet.has(x))
        const cand = rebuild(new Set(nextActive))
        if (cand.length < this.best.length && this.test(cand, phaseName)) {
          active = nextActive
          n = Math.max(n - 1, 2)
          reduced = true
          break
        }
      }

      if (!reduced) {
        if (n >= active.length) break
        n = Math.min(active.length, n * 2)
      }
    }
  }

  // Phase 1A: Top-level item ddmin
  shrinkTopLevelItems() {
    const src = this.best
    const items = parseTopLevelItems(src)
    const removableIdx = items
      .map((it, idx) => (it.removable ? idx : -1))
      .filter((idx) => idx >= 0)
    if (removableIdx.length === 0) return

    const rebuild = (keepSet) => {
      let out = ''
      for (let i = 0; i < items.length; i += 1) {
        if (!items[i].removable || keepSet.has(i)) {
          out += src.slice(items[i].start, items[i].end)
        }
      }
      return out
    }

    this.ddmin(removableIdx, rebuild, 'p1-items')
  }

  // Phase 1B: Function body statement & block ddmin
  shrinkBlockAt(innerStart, innerEnd, phaseName) {
    const base = this.best
    const prefix = base.slice(0, innerStart)
    const blockSrc = base.slice(innerStart, innerEnd)
    const suffix = base.slice(innerEnd)
    const stmts = parseBlockStatements(blockSrc)
    const removableIdx = stmts
      .map((st, idx) => (st.removable ? idx : -1))
      .filter((idx) => idx >= 0)
    if (removableIdx.length === 0) return false

    const beforeLen = this.best.length
    const rebuild = (keepSet) => {
      let mid = ''
      let lastEnd = 0
      for (let i = 0; i < stmts.length; i += 1) {
        if (!stmts[i].removable || keepSet.has(i)) {
          mid += blockSrc.slice(stmts[i].start, stmts[i].end)
        }
        lastEnd = stmts[i].end
      }
      if (lastEnd < blockSrc.length) mid += blockSrc.slice(lastEnd)
      return prefix + mid + suffix
    }

    this.ddmin(removableIdx, rebuild, phaseName)
    return this.best.length < beforeLen
  }

  shrinkFunctionBodies(entryOnly = false) {
    const bodies = findFunctionBodies(this.best).filter((b) => !entryOnly || b.priority === 0)
    for (let bi = 0; bi < bodies.length && this.budgetLeft(); bi += 1) {
      // Re-locate bodies on updated `this.best` by function name so offsets never go stale.
      const currentBodies = findFunctionBodies(this.best)
      const target = currentBodies.find((b) => b.name === bodies[bi].name)
      if (!target || target.innerEnd - target.innerStart < 8) continue
      this.shrinkBlockAt(target.innerStart, target.innerEnd, entryOnly ? 'p1-entry' : 'p1-stmts')
    }
  }

  // Phase 1C: Recursively shrink inner `{ ... }` compound blocks (loops, ifs, match arms)
  shrinkNestedBlocks() {
    for (let pass = 0; pass < 2 && this.budgetLeft(); pass += 1) {
      let changed = false
      const tokens = scanRust(this.best)
      const braceMap = buildBraceMap(tokens)
      // Collect nested `{ ... }` spans with at least 2 statements inside.
      const spans = []
      for (const [openIdx, closeIdx] of braceMap.entries()) {
        const innerStart = tokens[openIdx].end
        const innerEnd = tokens[closeIdx].start
        if (innerEnd - innerStart < 20) continue
        const inner = this.best.slice(innerStart, innerEnd)
        // Skip struct/enum definitions (no `;` and no nested `{` statement blocks)
        if (!inner.includes(';')) continue
        spans.push({ innerStart, innerEnd, size: innerEnd - innerStart })
      }
      // Shrink larger nested blocks first (re-scanning after any accepted reduction)
      spans.sort((a, b) => b.size - a.size)
      const seenSizes = new Set()
      for (const sp of spans) {
        if (!this.budgetLeft()) break
        const sig = `${sp.innerStart}:${sp.innerEnd}`
        if (seenSizes.has(sig)) continue
        seenSizes.add(sig)
        if (this.shrinkBlockAt(sp.innerStart, sp.innerEnd, 'p1-nested')) {
          changed = true
          break // offsets shifted; re-scan cleanly
        }
      }
      if (!changed) break
    }
  }

  // Phase 2A: Collapse `if cond { a } else { b }` -> `a` or `b`, unwrap bare `{ a }`, simplify `black_box(x)`
  simplifyControlFlowAndExprs() {
    // 1. Strip `black_box(...)` wrappers if they aren't needed to reproduce
    for (let guard = 0; guard < 20 && this.budgetLeft(); guard += 1) {
      const m = this.best.match(/(?:(?:core|std)::hint::)?black_box\s*\(/)
      if (!m || m.index === undefined) break
      const openPos = m.index + m[0].length - 1
      const closePos = findMatchingParen(this.best, openPos)
      if (closePos < 0) break
      const inner = this.best.slice(openPos + 1, closePos)
      const cand = this.best.slice(0, m.index) + `(${inner})` + this.best.slice(closePos + 1)
      if (!this.test(cand, 'p2-expr')) break
    }

    // 2. Collapse `if <cond> { <then> } else { <else> }` -> `{ <then> }` or `{ <else> }`
    for (let guard = 0; guard < 25 && this.budgetLeft(); guard += 1) {
      let anyHit = false
      const tokens = scanRust(this.best)
      const braceMap = buildBraceMap(tokens)

      for (let i = 0; i < tokens.length && this.budgetLeft(); i += 1) {
        if (tokens[i].kind !== 'ident' || tokens[i].text !== 'if') continue
        // Find the `{` of the then-branch
        let pDepth = 0
        let bDepth = 0
        let thenOpen = -1
        for (let j = i + 1; j < tokens.length; j += 1) {
          const t = tokens[j]
          if (t.kind === 'paren_open') pDepth += 1
          else if (t.kind === 'paren_close') pDepth = Math.max(0, pDepth - 1)
          else if (t.kind === 'bracket_open') bDepth += 1
          else if (t.kind === 'bracket_close') bDepth = Math.max(0, bDepth - 1)
          else if (pDepth === 0 && bDepth === 0 && t.kind === 'brace_open') {
            thenOpen = j
            break
          }
        }
        if (thenOpen < 0) continue
        const thenClose = braceMap.get(thenOpen)
        if (thenClose === undefined) continue

        // Check for matching `else { ... }`
        const hasElse =
          thenClose + 2 < tokens.length &&
          tokens[thenClose + 1].kind === 'ident' &&
          tokens[thenClose + 1].text === 'else' &&
          tokens[thenClose + 2].kind === 'brace_open'

        const ifStart = tokens[i].start
        const thenBlock = this.best.slice(tokens[thenOpen].start, tokens[thenClose].end)

        if (hasElse) {
          const elseOpen = thenClose + 2
          const elseClose = braceMap.get(elseOpen)
          if (elseClose === undefined) continue
          const elseBlock = this.best.slice(tokens[elseOpen].start, tokens[elseClose].end)
          const endPos = tokens[elseClose].end
          const candThen = this.best.slice(0, ifStart) + thenBlock + this.best.slice(endPos)
          if (this.test(candThen, 'p2-if')) {
            anyHit = true
            break
          }
          const candElse = this.best.slice(0, ifStart) + elseBlock + this.best.slice(endPos)
          if (this.test(candElse, 'p2-if')) {
            anyHit = true
            break
          }
        } else {
          // Single-arm `if cond { body }` -> try unwrapping to `{ body }`
          const endPos = tokens[thenClose].end
          const candThen = this.best.slice(0, ifStart) + thenBlock + this.best.slice(endPos)
          if (this.test(candThen, 'p2-if')) {
            anyHit = true
            break
          }
        }
      }
      if (!anyHit) break
    }

    // 3. Loop trip-count reduction: shrink `0..N`, `while fuel > 0` initializers, `for _ in 0..N`
    const tripPatterns = [
      /\b(\d+)(\.\.=?)\s*(\d+)([iu](?:8|16|32|64|128|size))?/g,
      /\b(fuel\w*\s*(?::\s*\w+)?\s*=\s*)(\d+)([iu]\w*)?/g,
    ]
    for (const pat of tripPatterns) {
      if (!this.budgetLeft()) break
      const matches = Array.from(this.best.matchAll(pat))
      for (const m of matches) {
        if (!this.budgetLeft()) break
        const isRange = m[2] === '..' || m[2] === '..='
        const rawNum = isRange ? Number(m[3]) : Number(m[2])
        if (!Number.isFinite(rawNum) || rawNum <= 1) continue
        const tries = [1, 2, Math.floor(rawNum / 2)].filter((v, idx, a) => v < rawNum && a.indexOf(v) === idx)
        for (const small of tries) {
          if (!this.budgetLeft()) break
          const repl = isRange
            ? `${m[1]}${m[2]}${small}${m[4] ?? ''}`
            : `${m[1]}${small}${m[3] ?? ''}`
          const cand = this.best.slice(0, m.index) + repl + this.best.slice(m.index + m[0].length)
          if (this.test(cand, 'p2-trip')) break
        }
      }
    }
  }

  // Phase 2B: Final line-level ddmin cleanup (removes leftover dead imports/comments/blank lines)
  shrinkLinesDdmin() {
    const src = this.best
    const lines = src.split('\n')
    const removable = []
    for (let i = 0; i < lines.length; i += 1) {
      const trimmed = lines[i].trim()
      if (trimmed.length === 0) continue
      // Don't waste attempts deleting crate attributes, required entry attrs, or entry signatures
      if (
        trimmed.startsWith('#![') ||
        trimmed === '#[unsafe(no_mangle)]' ||
        trimmed === '#[cfg(not(mires))]' ||
        trimmed === 'rust_entry();' ||
        /^pub\s+fn\s+rust_entry\b/.test(trimmed) ||
        /^fn\s+main\b/.test(trimmed)
      ) {
        continue
      }
      removable.push(i)
    }
    if (removable.length === 0) return

    const rebuild = (keepSet) => {
      const out = []
      for (let i = 0; i < lines.length; i += 1) {
        if (!removable.includes(i) || keepSet.has(i)) {
          out.push(lines[i])
        }
      }
      return out.join('\n')
    }

    this.ddmin(removable, rebuild, 'p2-lines')
  }

  // Collapse consecutive blank lines for readable output (only if predicate accepts)
  tidyWhitespace() {
    const cleaned = this.best.replace(/\n{3,}/g, '\n\n')
    if (cleaned !== this.best && this.budgetLeft()) {
      this.test(cleaned, 'p2-tidy')
    }
  }
}

function findMatchingParen(src, openPos) {
  let depth = 0
  for (let i = openPos; i < src.length; i += 1) {
    const ch = src[i]
    if (ch === '"') {
      i += 1
      while (i < src.length && src[i] !== '"') {
        if (src[i] === '\\') i += 2
        else i += 1
      }
    } else if (ch === '(') {
      depth += 1
    } else if (ch === ')') {
      depth -= 1
      if (depth === 0) return i
    }
  }
  return -1
}

// ============================================================================
// Main Execution
// ============================================================================

const shrinker = new Shrinker(initialSrc)

// Phase 1: Coarse structural ddmin
// 1a) Shrink `rust_entry` / `main` body FIRST so unused helpers/structs/enums become dead!
shrinker.shrinkFunctionBodies(true)
// 1b) Bulk-drop dead top-level items (often drops 90% of the file in 1-5 steps!)
if (shrinker.budgetLeft()) {
  shrinker.shrinkTopLevelItems()
}
// 1c) Shrink remaining helper function bodies + nested compound blocks
if (shrinker.budgetLeft()) {
  shrinker.shrinkFunctionBodies(false)
}
if (shrinker.budgetLeft()) {
  shrinker.shrinkNestedBlocks()
}
// Re-run top-level items after helper/nested reductions may have dropped more references.
if (shrinker.budgetLeft()) {
  shrinker.shrinkTopLevelItems()
}

// Phase 2: Expression/CFG simplification + re-shrink newly simplified blocks + line ddmin polish
if (shrinker.budgetLeft()) {
  shrinker.simplifyControlFlowAndExprs()
}
if (shrinker.budgetLeft()) {
  shrinker.shrinkFunctionBodies(false)
}
if (shrinker.budgetLeft()) {
  shrinker.shrinkTopLevelItems()
}
if (shrinker.budgetLeft()) {
  shrinker.shrinkLinesDdmin()
}
shrinker.tidyWhitespace()

// Fast `--shrink-opt-diff` final oracle verification!
let verifiedFinal = true
let verifyCalls = 0
if (finalVerifyCmd) {
  verifyCalls += 1
  if (!runPredicate(finalVerifyCmd, shrinker.best)) {
    // Binary-search checkpoints to find the smallest checkpoint that STILL reproduces against oracle.
    let lo = 0
    let hi = shrinker.checkpoints.length - 1
    let bestVerifiedIdx = 0
    while (lo <= hi) {
      const mid = (lo + hi) >> 1
      verifyCalls += 1
      if (runPredicate(finalVerifyCmd, shrinker.checkpoints[mid])) {
        bestVerifiedIdx = mid
        lo = mid + 1
      } else {
        hi = mid - 1
      }
    }
    shrinker.best = shrinker.checkpoints[bestVerifiedIdx]
    verifiedFinal = bestVerifiedIdx > 0 || runPredicate(finalVerifyCmd, shrinker.best)
  }
}

fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true })
fs.writeFileSync(outputPath, shrinker.best, 'utf8')
fs.rmSync(resolvedWork, { recursive: true, force: true })

const finalLines = countLines(shrinker.best)
const summary = {
  inputLines: initialLines,
  finalLines,
  inputBytes: initialSrc.length,
  finalBytes: shrinker.best.length,
  steps: shrinker.evals,
  cacheHits: shrinker.cacheHits,
  fastOptDiff: Boolean(fastCmdTemplate),
  verifyCalls,
  verifiedFinal,
  phaseStats: shrinker.phaseStats,
  outputPath,
}

if (jsonOut) {
  process.stdout.write(`${JSON.stringify(summary)}\n`)
} else {
  const modeNote = fastCmdTemplate ? `, opt-diff verified in ${verifyCalls} oracle call(s)` : ''
  console.log(
    `shrunk: ${initialLines} -> ${finalLines} lines (${shrinker.evals} steps, ${shrinker.cacheHits} cached${modeNote}) -> ${outputPath}`
  )
}
