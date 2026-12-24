# yjs ports

The ports implement the part of `yjs` 13.6.33 and `lib0` that the program of
`libraries/yjs/reference.mjs` reaches, function by function: `Doc`, transactions and their cleanup,
the struct store, items and the YATA conflict resolution, garbage collection and merging, delete sets,
`YText`, `YArray`, `YMap` with their search markers, and update format V1. These keep the original's
order of work: the first pivot of `findIndexSS`, `tryGcDeleteSet` before `tryMergeDeleteSet`,
`tryToMergeWithLefts`, the merge of `_mergeStructs` from the end, the 80 search markers with their
timestamps, and the chunked encoder (100 bytes, then doubling).

| Language | Main records | Differences from the original's structure | Library facilities in the hot path |
| --- | --- | --- | --- |
| Rust | `Struct` and `Type` in two `Vec` arenas with free lists, linked by typed `Handle<T>`; an item's content is an `enum`, a GC is the variant `Content::Gc`. | See "Forced deviations". | `mires::collections::HashMap` / `HashSet` (host `Map`), `Vec`, `sort_by_key`; bounds-checked indexing; strings are UTF-8 |
| ReScript | Mutable records linked by `option`, which costs nothing here (`undefined` or the record), compared with `===`; the content is a variant with mutable fields. | A GC is an item record with the content `Collected`, so its other fields are unused. | JS `Map`, `Set`, `Array` with native `sort` and `splice`, `Uint8Array`, `DataView`, `TextEncoder` / `TextDecoder`; unchecked reads |
| Melange | The ReScript port's records and variants, with `==` on references. | As ReScript. | The same host classes, through typed externals; unchecked reads |
| js_of_ocaml | The Melange port's records, but the links are not options: the sentinels `nil`, `no_type` and `no_id` stand for null. | As ReScript; also see "Forced deviations". | Hand-written growable array and hash table, `Array.stable_sort`, `Array.sub/append/blit`, `Uint8Array`, `DataView`; UTF-8 through `Js.to_string` / `Js.string`; unchecked reads |
| Scala.js | `Struct` with subclasses `GC` and `Item`, `Content` and `AbstractType` classes, references as in the original. | None beyond the common ones. | `js.Array`, `js.Map`, `js.Set`, native `sort`, `Uint8Array`, `DataView`; hand-written UTF-8 in both directions |
| Dart | Classes as in Scala.js. | None beyond the common ones. | `List`, `Map` (insertion ordered), `Set.identity`, `Uint8List`, `ByteData`; `utf8.decoder`, hand-written encoding |
| Kotlin/JS | Classes as in Scala.js. | None beyond the common ones. | `ArrayList` (range-checked), `LinkedHashMap`, `HashSet`, `ByteArray`, `DataView`; `decodeToString`, hand-written encoding |
| Elm · persistent data | Immutable records in two persistent `Array`s of the document; a link is an index, or negative for null. | See "Forced deviations". | `Array`, `Dict`, `Set`, `List`, `List.sortBy` (native sort), `elm/bytes` for buffers, UTF-8 and floats |
| GopherJS | One flat `*Struct` for items and GCs, one `*Content` and one `*Type`, each with a kind field. | See "Forced deviations". | Slices with bounds checks, `append`, `copy`, Go maps under a small insertion-ordered map; strings are UTF-8 |

## Common to all ports

- An update always arrives after the ones it depends on, so nothing is ever pending. The pending
  structs and delete sets of Yjs are not ported: a missing dependency, a clash of client ids or an
  unknown root type throws.
- Out of scope, as the program never uses them: subdocuments, undo, relative positions, `gcFilter`,
  text attributes, embeds and XML types. The walks that text attributes cause without attributes
  (`minimizeAttributeChanges`, `insertNegatedAttributes`, `cleanupFormattingGap`) are kept.
- Events are built and recorded for the type and its parents, as in the original; no type is observed,
  so nobody receives them. The `update` message of every transaction is encoded, also when the
  listener ignores it.
- `getContent()[index]` reads the element and does not build an array.
- The clock of the search markers belongs to the document, where Yjs has one for the whole module.
  Only markers of one type are compared, so the choices are the same. This was compared with an
  instrumented copy of the original: after every corpus case the number, indexes and positions of the
  markers and the number of timestamps are equal in all five ports.
- Client ids, clocks and lengths are below 2^31 and use the language's 32-bit integers.
- `transact` has no `try`/`finally`: an exception ends the run.

## Forced deviations

- **Rust.** Items, types and their neighbours form cycles. The arena is the usual safe answer; with
  `Rc<RefCell<…>>` each neighbour read would count references and check a borrow. Its consequences:
  - The structs of a client are a list of handles, so a binary search reads the arena at every step.
  - A merged or collected struct is put on a free list, where the original leaves it to the garbage
    collector. `_mergeStructs` holds ids instead of items, because a slot can be reused before the merge.
  - A shared type belongs to a document from its creation. Its operations are methods of `Doc`.
  - The current transaction is moved out of the document while a library operation runs, and nested
    `transact` calls find it there, so there is no `RefCell` that could be borrowed twice. The only
    `RefCell` is the program's log.
- **GopherJS.** Every function that calls a func value or an interface method is compiled into a
  resumable state machine. So `transact(f)` is a `begin` / `end` pair, the update listener is a struct,
  the contents are one record with a kind field, and the merge sort of the delete sets has its
  comparison written out. Go maps promise no order, so the maps whose order matters keep a slice of
  entries as well.
- **ReScript, Melange, js_of_ocaml.** A record type has one shape, so GCs and items share it. `gc` still
  puts a new record into the store, as the original does, and the old item keeps its links. The parent
  id of a decoded item has a field of its own (`parent` holds either a type or an id in the original);
  Elm keeps it beside the item until the item is integrated.
- **js_of_ocaml** allocates a block for each `Some`, hence the sentinels. `Js.Unsafe` is only for the
  boundary and `Hashtbl` has no defined order, so the maps and sets are a hash table in OCaml whose
  entries are linked in insertion order. A type is hashed by the id of its item. Text contents are JS
  strings, because positions count UTF-16 units; keys are OCaml strings.
- **Elm** has neither mutation nor references, so this port differs most:
  - The document is one value that every operation takes and returns. Changing one field of an item
    copies the item, its 32-way array nodes from leaf to root, and the document record.
  - Every step along a link is an `Array.get`. The structs of a client are an `Array` of indices, so an
    insertion or a merge in the middle rebuilds the array.
  - Merged and collected items stay in the array until the document is dropped, because other items
    may still hold their index. The original's garbage collector frees them.
  - The encoder stages V1 byte writes as `Bytes.Encode` instructions in chunks starting at 100 bytes.
    Each full chunk becomes a byte buffer, and the final update concatenates the buffers.
    A float or string stays in one chunk. `Bytes.Decode` reads the update by offset.
    The float32 representability check uses a four-byte encode and decode.
  - `Dict` iterates in key order where `Map` uses insertion order. The original sorts the clients
    before it writes them, and the other loops give the same result in any order.
  - A listener returns what it adds to an outbox that the program empties, so it cannot start a
    transaction and there is never more than one to clean up.
  - The markers are a list with the latest first; replacing one rebuilds the list.
  - Where the original throws while integrating, the document records the failure and the program reports
    it at the end. Truncated updates, unknown root names and unsupported content tags fail decoding.
    The workload exchanges valid V1 updates.

## What favours or hurts a language

- **Text.** Yjs counts UTF-16 units and writes UTF-8. Rust and Go strings are UTF-8, so writing copies
  bytes without conversion. In exchange their text contents store their length in units, counted once
  when they are created, and a cut is only a byte offset while the text is ASCII, which it always is in
  this corpus. The original uses the native `encodeInto` and `TextDecoder`; the Scala.js, Dart and
  Kotlin ports encode short strings by hand, Scala.js also decodes by hand.
- **Checks.** Rust, Dart, Kotlin and GopherJS check indexes; Scala.js (production mode) and the
  original do not. GopherJS does not validate the UTF-8 it reads; the others do.
- **Maps.** Scala.js, Dart, Rust and GopherJS end up on a host `Map`. Kotlin's `LinkedHashMap` is an open
  hash table compiled to JavaScript. Iteration costs more than the original's `forEach`: Scala.js makes
  a tuple for each entry, Rust copies keys and values into two arrays. GopherJS wraps each entry and
  hashes a pointer key through a generated string. There is one such map or more in every transaction.
- **Identity.** In Kotlin, `Struct` and `AbstractType` override `hashCode` with their clock, because the
  default defines a hidden property on the object. `equals` stays identity.
- **Allocation.** GopherJS allocates a slice header for each `append`. Rust ids are `Copy` structs, which
  Mires copies as objects where the original shares a reference.
- **ReScript and Melange** are the closest to the original in representation and use the same host
  classes, encoders and decoders. Both box every plain value of a map or array in the driver's `Plain`,
  and Melange also boxes each number, string and array (`Value.t`), as js_of_ocaml and Elm do.
- **js_of_ocaml** pays for its table in compiled code and grows arrays by copying in a loop where the
  original has `push` and `splice`. Text is checked for ASCII in both directions, and decoding goes through
  a byte string first. It does not reject invalid UTF-8; neither does Elm.
- **Elm** pays for persistent document updates and intermediate encoder instructions. Its wire
  updates are contiguous buffers. A decoder loop handles each variable-length group and the byte hash.
- The marker check above was repeated for these four ports with a sample after every edit: the count,
  index, item, item length and age order of all markers of the edited peer, and the number of timestamps
  in total, equal those of the original in every corpus case.
