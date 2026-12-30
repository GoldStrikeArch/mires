# Zod core

[Port notes](../../ports/zod/NOTES.md) · [Third-party notices](../THIRD-PARTY-NOTICES.md)

`zod@4.6.7`, the parsing core of Zod 4 for a realistic subset of its schemas. A run builds the described schema with the language's own combinators, parses every value as `safeParse` does and finalizes the issues with Zod's English messages.

## Input

`{ schema, defs?, values, detail? }`. A schema is `{ type, checks?, message?, abort?, ... }`:

- `string`, `number`, `boolean` (each with `coerce`), `int`, `email`, `url`, `uuid`, `null`, `undefined`, `any`, `unknown`, `never`, `literal`, `enum`
- `array`, `tuple` (with `rest`), `object` (`mode` strip, strict or loose, or a `catchall`), `record`, `union`, `discriminatedUnion`, `intersection`
- `optional`, `nullable`, `default`, `catch`, `transform`, `pipe`, `ref` (`z.lazy` on an entry of `defs`, which may be recursive)
- checks: `minLength`, `maxLength`, `length`, `regex`, `startsWith`, `endsWith`, `includes`, `trim`, `toLowerCase`, `gt`, `gte`, `lt`, `lte`, `multipleOf`, `refine`, `superRefine`

Transforms and refinements are named, and every port contains the same ones as `functions.mjs`. Values are JSON data. Each side reads them as untyped JavaScript values.

## Output

`{ valid, invalid, issues, data, errors }`: how many values passed and failed, the number of issues, a hash of the parsed output and a hash of the issues (code, path, message). The hashes sample: a text by its length and its first, middle and last unit, a number by its integer part modulo 2^31 and ten fraction bits. Some wrong results can therefore keep the hash. With `detail`, `results` has every output, every issue with all its fields and the flattened error in full. The corpus always asks for it. The bench and stress cases do not, so `verify.mjs` compares the stress inputs once more in full.

The digest is part of each run on every side. In the package it takes about a quarter of the time on the stress cases.

## JavaScript comparisons

- **`reference.mjs`** is the package as published. Zod compiles a parser for each object schema with `new Function`, and `result.error` is a subclass of `Error`. It has no stack trace: Zod sets `Error.stackTraceLimit` to 0 around the constructor, and only `parse()` captures frames.
- **`restricted.mjs`** is the same package with `jitless: true` and with a plain class for the error, passed to Zod's own `_safeParse`.
- **`elm-control.mjs`** also disables the memoizer through Zod's configuration hooks. It still allocates fresh outputs. Use this control only for JSON trees, since cycles and shared references require identity tracking.

The ports implement the interpreted parser. Compare all ports to the published package for end-to-end costs. Use `restricted` to isolate generated code and error construction, then use the extra Elm control to isolate memoization. Elm retains its own immutable structures, batching and synchronous host calls. These controls do not establish equal memory use.

## Representation

The table describes the usual representations. Language-specific differences are listed below and in [the port notes](../../ports/zod/NOTES.md).

| Zod | Typical port |
|---|---|
| payload `{ value, issues, aborted }`, one per `run`, shared or fresh exactly where Zod shares or creates it | a payload object or record with the same three parts |
| `payload.issues`, a growing array; `prefixIssues` puts the key in front of each issue's `path` array | the language's growable array for both |
| `values` of enum, literal and the wrappers that forward them: a `Set` | the language's hash set |
| the discriminated union's `Map` from value to option, built on first use | the language's hash map, built on first use |
| `keySet` of an object's declared keys: a `Set` | the language's hash set |
| the intersection's `unrecKeys` and `keyIssues`: a `Map` each | the language's hash map |
| the memoizer for recursive schemas: a `WeakMap` from input to its entries | a `WeakMap` |
| output objects and arrays: new JavaScript objects and arrays | new JavaScript objects and arrays, through the normal bindings |
| `optin`, `optout`, `values`, `propValues`: computed on first read, then kept | lazy values |

- A hash collection without an order (Rust, OCaml in js_of_ocaml, Go) has a list of its keys in insertion order beside it.
- Elm has no mutation, hash collections or object identity. It uses lists, `Set` and `Dict`, and has no memoizer. `ports/zod/NOTES.md` lists what follows from that.
- Expressions are Zod's own sources, run by the host's `RegExp`.

## Limits

- Not covered: bigint, dates, files, maps and sets, template literals, partial and loose records, codecs, async parsing, locales other than English, `formatError` and `treeifyError`.
- Not ported, because Zod builds them once per schema and never reads them while parsing: the patterns behind template literals, `optionalKeys`, the `bag`, the hooks for JSON Schema.
- Length checks run on any value with a `length`, as in Zod, so `{ length: 2 }` can be too long for a string. The other checks are described only for the types they accept.
- A function appears only under a name that an input object inherits, such as `toString`. It is reported as a function. Its `length` is not checked.
- Property names and texts in schemas are well-formed. Text in values may hold lone surrogates.
- A schema that Zod rejects with an exception, and an intersection that it cannot merge, must throw in the ports. The message is not compared, because release builds in Rust and Melange drop it.

## Checks

- `node tools/check.mjs --library zod`: 139 cases.
- `node libraries/zod/verify.mjs`: both interpreted JavaScript controls on the corpus, then both controls and all ports on 200,000 stress values in full (seed 1, 40 slices of 5,000).
- `node libraries/zod/check-memoizer.mjs` checks identity-table writes and configuration restoration for the Elm control in a separate, untimed process.
- `node libraries/zod/fuzz.mjs [count] [seed]`: random schemas and values, in full.
