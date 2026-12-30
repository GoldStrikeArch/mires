# xterm.js ports: deviations

Every port follows `node_modules/@xterm/xterm/src/common` function by function: the same transition table, the same three words per cell, the same circular list, the same reflow. Differences are listed here.

## All ports

- Event emitters are direct calls. Where the original moves markers through three listeners per marker, the ports loop over the markers. `restricted.mjs` does the same to the npm code; compare with it.
- The idle timers that shrink line arrays after a resize are left out, in the reference too.
- Buffer, buffer service and link service are one object graph without dependency injection. Options are plain fields.
- Extended attributes are immutable values where the original clones a mutable object before changing it.
- Quirks of the original that change the result are kept, for example the UTF-8 decoder that stops at a kept continuation byte 0x80, and ED 1, which ignores the scrollback when it unwraps the next line.
- Rows that are not in the line list (CONTRACT.md, "Where the reference throws") are unspecified. Such inputs may panic in Rust.

## Rust

- A list owns its lines, so reflow takes lines out of the list and puts them back instead of holding a second reference. A copy inside one line is `copy_cells_within`.
- Combined text and extended attributes per column are a `HashMap<usize, T>`, as in the Kotlin, Scala.js and Go ports. This keeps the integer-keyed map used by the original.
- RIS resets the parser, which is running at that moment, so it is a variant of the ESC handler and not a function.
- Replies are kept in the terminal and taken after each write, instead of a callback that borrows the recorder.

## ReScript

- The detailed result is written out as one literal. A record spread puts the added fields first in reverse order, and key order counts.
- `Ints.res` binds unchecked index access, which `TypedArray` lacks.

## Melange and jsoo

- They share all modules but `host.ml` and the entry, byte for byte.
- Transitions are typed records instead of packed bytes. Tab stops are an integer set.
- Combined text and extended attributes are an integer `Hashtbl`.
- The parser has three written-out loops for runs of characters. One function with a predicate costs a curried call per character in Melange.

## Scala.js, Dart, Kotlin

- Kotlin has `IntArray` and Scala.js `Array[Int]` (an `Int32Array` in JavaScript) where the original has a `Uint32Array`.
- Scala.js has no `String.codePoints()`, so repeated characters are decoded by hand.

## GopherJS

- The generator writes into its buffer by index instead of with `append`, which is a slow call per byte.
- One closure stands in for the method expression `(*js.Object).String`, which GopherJS miscompiles.
- `strconv` instead of `fmt`, for size.

## Elm (hybrid)

Elm runs everything: generator, decoders, parser, terminal, reflow and hashes, on persistent data. `js/index.js` only passes the input in and the result out. There are no typed arrays and no mutation, so this port shows what persistent data costs, not what the algorithm costs.

- A line is an `Array` of cell records with two dictionaries. Cells keep the same packed words.
- Bytes and code points are lists. A run of printable characters is split off the list instead of being a range.
- Functions on the circular list return the changes that the original announces as events, and markers follow them.
- Links keep their rows per screen, so that no marker object is shared.
- Parameters are a list in which each has its own sub-parameters.
- Each sequence has one handler. The original keeps a list of handlers and asks the older one if the newer declines, which no supported sequence needs. The Rust port keeps the lists.
- The terminal keeps its replies until the session takes them.
