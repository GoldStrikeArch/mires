# ProseMirror contract

[Port notes](../../ports/prosemirror/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

`prosemirror-model` 1.26.0 and `prosemirror-transform` 1.13.1, bundled together so that they share one
copy of the model. `program.mjs` holds the program, `reference.mjs` runs it on the npm packages, and
every port contains the same program next to its port of the library.

## Input

| Field | Meaning |
| --- | --- |
| `seed` | int32; seeds the generator that decides everything except letters |
| `salt` | added to `seed` for the generator of letters, so variants do the same work on other text |
| `blocks` | top-level blocks of the first document; 0 means `topNodeType.createAndFill()` |
| `edits` | random edits by one author |
| `undo` | how many history entries are undone and then redone after the edits |
| `rounds`, `burst` | collaboration rounds, and edits per author in each round |
| `expressions` | content expressions to parse; the output is the automaton's `toString()` or the error message |
| `probe` | run the fixed list of invalid calls and report the messages |
| `detail` | return documents and steps as JSON |

Both generators are mulberry32. Seven numbers are drawn for each edit, plus those for new content.

## Program

1. Build a schema (the basic and list schemas, plus tables, which add a `{2,3}` range and isolating nodes)
   and a random document.
2. Edit it. An edit picks an operation by weight and a place: near the cursor, or anywhere one time in
   five. The operations call what editor commands call: `replaceWith`, `delete`, `deleteRange`, `addMark`,
   `removeMark`, `canSplit` / `split`, `joinPoint` / `canJoin` / `join`, `findWrapping` / `wrap`,
   `liftTarget` / `lift`, `setBlockType`, `slice` / `replaceRange` / `replace`, `replaceRangeWith`,
   `setNodeMarkup`, `setNodeAttribute`, `setDocAttribute`, `addNodeMark`, `removeNodeMark`, `dropPoint`,
   undo and redo runs, and raw steps that nobody has checked.
3. Every edit inverts its steps, maps four anchors and the cursor, composes its step maps, inverts its
   mapping and validates the changed range. A throwing edit is rejected: the document stays as it was, and
   the message goes into the hash.
4. Undo and redo a run of history; save and load the document through JSON.
5. Collaborate. Two authors edit the same document. The first author's steps are merged where `Step.merge`
   allows it and travel as JSON; the second author's steps are rebased over them as `prosemirror-collab`
   does it, with mirrored maps. Steps that no longer apply are dropped and counted, and the rebased steps
   are applied to the first author's document, which must then equal the second author's.

## Output

`expressions`, `probes`, `phases` (size, blocks, hash of the document, hash of its text; after building,
editing and undoing), `operations` (for each operation in the order of `OPERATIONS`: applied, without
effect, rejected), `steps` (logged, after merging, undoable, undone), `differences` (`findDiffStart` and
`findDiffEnd` between phases), `restored` (JSON and redo give an equal document), `rounds` (steps of the
first author, sent, steps of the second author, rebased, cursor, size, blocks, two hashes, equal) and
`hash`, a running hash of all steps, inverses, maps, anchors, positions and messages. With `detail`, also
the documents and steps as JSON and the messages of the rejected edits. Key order is significant.

`restored[1]` can be false: some inverses of mark steps do not restore the exact set of marks. That is
upstream's behaviour and the ports reproduce it.

## Out of scope

- DOM parsing and serialization. The program does not run them, so the reference does not pay for them.
- API that the program never reaches: `childBefore` / `childAfter`, `marksAcross`, `Slice.insertAt` as a
  public entry, `ContentMatch.edge`, custom `toDebugString` and `leafText`, `attrs` and `validate` as
  functions, `Schema` specs that are themselves invalid.
- Incomplete expressions such as `paragraph (`, for which upstream prints the word "undefined", and
  expressions with astral characters, for which it prints half a surrogate pair.
- `v8InternHack`. Upstream looks up every cut string as a key of an empty object, so that V8 does not
  keep the parent string alive. It has no effect on results and no meaning for strings that are not V8's.
  The full reference keeps it. The second JS control omits the lookup and the unused empty-content
  compatibility call. It also drops the fourth argument to the descendant callback, which no visitor
  in the program reads. Both controls run the same editor program. Prepare the control with
  `node tools/prepare-references.mjs --library prosemirror` and compare it to the original with
  `node tools/check-restricted.mjs node prosemirror`.

Positions count UTF-16 units. The program never puts a position inside a surrogate pair, as an editor
does not either; ports whose strings cannot hold half a pair need not support it.

## Sizes

Every step copies the list of top-level blocks and each `resolve` scans it.
`big-document` uses 20,000 blocks and 8,000 edits. `long-session` makes 100,000
edits on 200 blocks. `undo-rebase` exercises inversion and collaboration.
