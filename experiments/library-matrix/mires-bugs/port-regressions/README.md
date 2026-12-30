# Compiler regressions exposed by the application ports

Reproduced with the workspace compiler at `0ea36594`, using the matrix's
`release-speed` settings on macOS arm64. After building the compiler with
`bash scripts/build.sh --locked` at the repository root, run this from
`experiments/library-matrix`.

```sh
node mires-bugs/port-regressions/check.mjs
```

The diagnostic checks the generated modules directly in Node, before bundling or
minification. It exits unsuccessfully while either regression is present. The
normal port checks use the equivalent implementations described below.

## Collecting cloned values from an insertion-ordered map

[values.rs](values.rs) inserts one key and an integer in a
`mires::collections::HashMap`. Calling `collectNum(42)` should return 42.
At this revision the iteration in `values().cloned().collect()` throws
`TypeError: Cannot read properties of undefined (reading 'next')`.

The [Excalidraw port](../../ports/excalidraw/NOTES.md) reserves the result
capacity, traverses the same values in insertion order and clones each handle
in a loop. The original expression also throws in the one-element scene.
After a compiler fix, check reordered elements and history in both build forms
before simplifying those loops.

## Returning a string snapshot through a callback

[snapshot.rs](snapshot.rs) stores an owned string in a host handle. Calling
`read(make("ö"))()` should return `"ö"`. Instead the two UTF-8 bytes are
interpreted as two JS characters, yielding `"Ã¶"`. The ASCII case passes.
This reproduces without React, a DOM or a bundler.

In the [cmdk port](../../ports/cmdk/NOTES.md), the first typed character of
`names` is `п`. The input initially contains the right character but the
controlled render writes `Ð¿` back to the field. The original owned-string
selector failed 13 of 20 corpus cases in Chrome and Firefox, including rewritten
calls. The port stores the immutable search text as `Box<str>` and takes an
owned snapshot for the selector. Recheck both rendering and output rows if
changing this representation.
