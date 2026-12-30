# xterm.js core contract

[Port notes](../../ports/xterm/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

`run(input)` opens the core terminal of `@xterm/headless` 6.0.0, feeds it bytes, resizes it, and returns the
cursor, the buffer sizes and a hash over every cell of both screens. Everything is synchronous.

## Input
Every field is always present.

| field | meaning |
|---|---|
| `cols`, `rows`, `scrollback`, `reflowCursorLine` | terminal options; all other options keep their defaults, logging is off |
| `writes`, `encoding`, `split`, `repeat`, `sizes` | the scripted part: `repeat` rounds of all `writes`, then a resize to each `[cols, rows]` of `sizes` |
| `schedule`, `bytes`, `chunk`, `resizeEvery`, `salt` | the generated part, after the scripted one |
| `detail` | also return replies, modes, icon name and the text of the active buffer |

`encoding: "utf16"` writes the strings as they are. `"utf8"` writes one byte per character (all characters are
below 256). `split > 0` cuts each string into writes of that many units.

## The program (`program.mjs`)
Every port contains the same program; only the fields above cross the boundary.
- A mulberry32 generator seeded with `salt` drives realistic output, one operation after the other in the order of
  `schedule`, until `bytes` are produced: `log` (coloured log lines with links and progress lines), `frame` (a
  full-screen program redrawing on the alternate screen), `unicode` (CJK, emoji, combining marks), `long` (wrapped
  lines), `fuzz` (random sequences of the whole supported set, malformed ones and invalid UTF-8; corpus only).
- The bytes are written in chunks of `1 + below(chunk)` bytes that ignore sequence and character boundaries.
- After every `resizeEvery` operations the terminal is resized to a random size, wherever the output is cut.
- After each write the cursor, base, viewport, line count and dirty rows go into the hash; after each resize the
  cursor and all visible cells; at the end both buffers completely (every cell's content word, attributes, combined
  text, extended attributes and link), tab stops, saved cursors, current attributes, links and their markers.
- The hash is `h = imul(h, 31) + v` in 32 bits, over UTF-16 code units for text.

## In scope
UTF-8 and UTF-16 decoding with state across chunks; the transition table and `EscapeSequenceParser.parse`; `Params`
with sub-parameters; OSC and DCS handlers; every CSI, ESC and C0/C1 handler of `InputHandler`; Unicode 6 widths;
charsets; `BufferLine` (three 32-bit words per cell, capacity kept on shrinking); `CircularList`; `Buffer` with
markers; reflow in both directions; `BufferSet`; `BufferService`; OSC 8 links with their markers.

## Out of scope
- `CSI t`: all window options are off by default, so the handler returns at once, here and in the ports.
- OSC 4, 10-12, 104, 110-112 (colours): the program never emits them.
- Log messages for unknown sequences. Logging is off; the ports' fallbacks do nothing. Benched inputs contain no
  unknown sequence.
- Screen-reader mode, Windows modes, mouse reports, the asynchronous `write` queue and asynchronous handlers.
- The idle timers that shrink line arrays after a resize: `reference.mjs` removes them.
- Event plumbing. The reference pays for it, the ports do not, so `restricted.mjs` is a second JavaScript control: the
  npm code with direct calls in place of single-listener events and one loop over a buffer's markers in place of three
  listeners per marker. Report both comparisons to distinguish the cost of event dispatch.

## Where the reference throws
`@xterm/headless` 6.0.0 throws a `TypeError` in three situations. The program avoids them, and what a port does there
is unspecified.
- Widening by one or two columns when wrapped rows end in wide characters (`reflowLargerGetLinesToRemove` runs past
  the wrapped group). Random widths are multiples of 4.
- ED 1 with the cursor in the last column when the row index after the cursor has no line. `fuzz` moves the cursor to
  the first column first.
- Output after a resize that left fewer lines than the viewport needs (about 1 in 500 `fuzz` seeds with 3 to 100 rows
  of scrollback). Where it does not throw, it may write into a slot past the end of the line list that still refers to
  another row's line. The corpus seeds, and their variants 1, 17 and 319, never use a row that is not in the list.

A lone surrogate never carries a combining mark in the corpus, so ports may store combined text in any Unicode string.

## Timed work

Each port runs the same input generator and hashes both screens. Session setup,
writes, resizes, reflow and recording all contribute to the measured time.
