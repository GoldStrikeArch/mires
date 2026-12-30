# acorn 8.19.2: `parse`

[Port notes](../../ports/acorn/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

`run(input)` parses every source text with acorn's algorithm into the language's own AST node types, walks each AST and returns digests.

## Input
```
{ sources: string[], sourceType: "script" | "module", ecmaVersion: integer,
  locations: boolean, ranges: boolean, comments: boolean, detail: boolean }
```
Every field is always present. `ecmaVersion` is 3, 5, or a year from 2015 to 2026 (acorn subtracts 2009 from a year). acorn 8.19.2 tests nothing above 2026, so 2026 is the same as `"latest"`. Source texts are well-formed UTF-16: escapes may name lone surrogates, raw text does not contain them.

## Output
`{ files: File[] }`, one entry per source:
- accepted: `{ ok: true, nodes, types, comments, hash }`: the node count, the counts per node type (only the types that occur, in the order of `NODE_TYPES`), the number of comments (0 unless `comments`) and the signed 32-bit hash. With `detail`, also `tree` (ESTree JSON) and `commentList`.
- rejected: `{ ok: false, message, pos, line, column, raisedAt }`: acorn's `SyntaxError` message, which ends in `(line:column)`, its `pos` and `loc`, and the tokenizer position at the time.

All positions are UTF-16 code units, whatever the port's text representation.

## The walk
`digest.mjs` is the definition. `fields` gives each node type's fields and their order; a field that an older `ecmaVersion` leaves off a node counts as `false`, `null` or `[]`. The hash starts at `0x811c9dc5`, and `mix(x)` is `hash = imul(hash ^ x, 0x01000193)`. Order of mixing:
- node: ordinal in `NODE_TYPES` + 1, `start`, `end`, the four `loc` numbers if present, the two `range` numbers if present, then its fields. An absent child mixes 0.
- list: its length, then each element (a hole is an absent child).
- text: every UTF-16 unit, then the length + 1. An absent optional text mixes 0.
- flag: 1 or 0.
- literal value: a tag (0 null, 1 boolean, 2 number, 3 string, 4 bigint, 5 regexp), then the value. Numbers are split into exact 32-bit pieces.
- comments, after the tree: block flag, span, text.

In the JSON a BigInt's `value` is `null` (its digits are in `bigint`). A regular expression's `value` is `{}`, or `null` when the host's `RegExp` constructor refuses the literal.

## In scope
The tokenizer with its context stack, every expression, statement, pattern, class and module form, scopes, strict mode, regular expression validation, all `ecmaVersion` checks, `locations`, `ranges` and `onComment` (`comments`).

## Out of scope
- `parseExpressionAt`, `tokenizer`, plugins, JSX, `sourceType: "commonjs"`.
- The options `allowReserved`, `allowReturnOutsideFunction`, `allowImportExportEverywhere`, `allowAwaitOutsideFunction`, `allowSuperOutsideMethod`, `allowHashBang`, `checkPrivateFields`, `preserveParens`, `program`, `sourceFile`, `directSourceFile`, `startLocation`, `strict`, `onToken`, `onInsertedSemicolon`, `onTrailingComma`. They keep their defaults, and code only they reach is not ported.
- Turning a host stack overflow into a `SyntaxError` (`catchStackOverflow`): where it happens depends on the engine. See the restricted control.
- A duplicate `__proto__` import attribute key, which acorn misses because it stores the keys on a plain object.

## Restricted control
Acorn wraps `parse` and every `parseExpression` in `catchStackOverflow`. The ports omit this stack-overflow handler. The secondary control runs the same program on Acorn with those two callbacks inlined and the handler removed. [The preparation script](prepare.mjs) checks both the published source and the resulting module against expected digests.

## Data

The matrix postinstall step generates `corpus.json` and `restricted/acorn.mjs`.
Run `node tools/prepare-references.mjs --library acorn` from the matrix directory to regenerate both.
[The corpus generator](corpus/make.mjs) combines grammar cases, deterministic edits and sources
from the installed React DOM, Rollup, Terser, xterm.js and JSZip bundles. The large workloads
also use TypeScript and a generated 24 MB program.

The Unicode tables in each port are source data. Regenerate them with
`node libraries/acorn/tables.mjs` when updating Acorn. The generator uses the workspace’s `rustfmt` for the Rust tables.
