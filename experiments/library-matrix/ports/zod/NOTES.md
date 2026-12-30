# Zod ports: deviations

Every port follows `node_modules/zod/v4/core` function by function: `schemas.js` with its interpreted object parser, `checks.js`, `util.js`, `core.js`, `parse.js`, `memoizer.js` and `locales/en.js`. The payload, the shared and the fresh payloads, the order of checks and issues, the abort rules, the double parse of an intersection and the scan of all union options are Zod's. `libraries/zod/CONTRACT.md` lists the data structures. Differences are listed here.

Go compares the result of `typeof` as a JavaScript string. Dart calls `Array.isArray`, as the npm implementation does.

Elm holds a list of all input values and processes up to 256 top-level values at a time. The usual digest-only runs release the parsed payloads after each batch. Full-detail runs keep the requested outputs. Compare peak memory separately because the input list, batches and host requests have different lifetimes from those in npm.

## All ports

- **No generated code.** Zod compiles each object schema with `new Function`. The ports have the interpreted parser that Zod uses with `jitless: true`. `libraries/zod/restricted.mjs` is the JavaScript arm with the same parser.
- **No `Error` object.** Zod's `result.error` is a subclass of `Error`. The ports return the finalized issues. `restricted.mjs` does the same.
- Schemas, checks and issues are enums, variants, sealed classes or structs in place of objects with string types and optional fields. Where Zod keeps the parse function of a schema in a closure, a port has a `match`, a virtual method or a closure, whichever is usual in the language.
- Facts about a schema that Zod keeps in a `WeakMap` beside it ("is it recursive?") are a field of the schema in Rust, Scala.js, Kotlin, Dart and Go.
- Zod's `memoizer.js` has two variables of the module, for the call in progress. ReScript, Melange and jsoo have them too. Rust, Scala.js, Kotlin, Dart and Go pass them in the context of the call.
- Expressions are Zod's own sources, compiled once by the host's `RegExp`.

## Text

- ReScript, Melange, Scala.js, Kotlin, Dart and Elm use JavaScript strings as they are.
- Rust, jsoo and Go have UTF-8 strings. The text of a value stays a JavaScript string there (`JsString`, `Js.js_string Js.t`, `*js.Object`), because a conversion replaces lone surrogates. Rust and Go store enum values, literals and discriminator keys as native strings. They require a lossless round trip before looking up an input string in these sets. Schema text is well-formed, so a lone surrogate cannot match a key, even U+FFFD. Both ports use native JavaScript string operations for `includes`, `startsWith` and `endsWith` on the original text.

## Collections

- `HashMap`, `Hashtbl` and Go's `map` have no order. Where Zod iterates a `Map` or `Set`, a list of the entries stands beside the table.
- In Rust and Go the `WeakMap` of the memoizer holds indices into a list of entries, because it can only hold JavaScript values.
- Kotlin's collections treat `undefined` as `null`, and hashing an object writes a hash code into it. Values from the input are therefore looked up through stand-ins for these two. Dart has a type for literals for the same reason.
- jsoo has the path of an issue as an OCaml list, because `Dynarray` cannot insert at the front. The others have a growable array and insert at the front, as Zod does with `unshift`.

## Per language

- **Rust**: schemas are `Rc`, and a lazy schema refers to its definition with `Weak`, since recursive definitions are cycles. The payload is moved from function to function. This lets recursive schema graphs drop at the end of a call.
- **ReScript, Melange, Elm**: `length` can be a text or an object in the input, so it can be `NaN` as a number. Zod's `if (length <= max) return` then reports an issue. ReScript and Melange compile `!(a <= b)` to `a > b`, and the build minifies Elm's branches the same way. The three test for `NaN`.
- **GopherJS** uses `interface{}` for literal map keys. An optional message is a `*string`, so an explicit empty message survives.

## Elm (hybrid)

Elm builds the schemas, parses, writes the messages and computes the digest. `js/index.js` passes the input in and the result out, and answers requests for `URL.canParse` and regular expressions outside the capabilities of `elm/regex`.

- Values stay `Json.Decode.Value`. Every read is a decoder that runs on demand. Output objects are built from a list by `Encode.object`. The length of an array is known only after its elements were read.
- JSON has no `undefined`, which Zod gives for a missing property. The host passes the value in once, and Elm compares with it.
- **No memoizer.** Elm has neither object identity nor a `WeakMap`. The memoizer makes cyclic input end and lets a shared object be parsed once. Input from JSON has neither, so the results are equal. The [Elm JavaScript control](../../libraries/zod/elm-control.mjs) runs the interpreted parser with identity tracking disabled. A [probe](../../libraries/zod/check-memoizer.mjs) on the first 1,000 seed-1 inputs of each stress workload counted writes to `WeakMap` keyed by input objects. The ordinary interpreted parser made 1,425 such writes on recursive unions and zero on records. The Elm control made zero on both. These counts measure registrations. Cache hits and elapsed time require separate measurements.
- The facts of a schema (`optin`, `optout`, `values`, `propValues`) are computed for all schemas after building, not on first read.
- `Dict` and `Set` are trees with comparable keys, here pairs of a tag and a text. The issues of a payload are a list with the latest first.
- Elm tentatively accepts each new host check. The host answers the pending requests synchronously in a batch. Elm reparses values that received a negative answer, including any fallback branches that become reachable, and drops the answers after that batch.
- There are no exceptions. Where Zod throws, the payload carries an event that ends the run.
- `elm/regex` sets the flag `g` and accepts `i` and `m`. Other flags, sources with literal line terminators and invalid expressions go through the host's `RegExp` constructor at schema construction, even with no values. The host resets `lastIndex` before each test and supplies the canonical pattern for failed checks. Elm decides the issues. The generated ZIP-code check runs directly in `elm/regex`.
- `String(x)` and `Number(x)` for coercion are written in Elm. `Math.imul` is computed from halves of 16 bits. Code points are counted with an expression for surrogate pairs.
- The port needs `elm/json` 1.1.4. Version 1.1.3 calls `value.hasOwnProperty` and throws for an input with a property of that name.
- `js/index.js` cannot give Elm the `length` of a function that an input inherits, so such a length check would differ. The contract excludes it.
