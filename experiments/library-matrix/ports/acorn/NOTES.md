# acorn ports: deviations

Every port follows `node_modules/acorn/dist/acorn.mjs` function by function: the same tokenizer with its context stack, the same order of checks, the same error positions. Scope names are lists that are searched from end to end, as acorn's `indexOf` does. Exports, private names, property names, attribute keys and group names are maps or sets, as acorn's `Object.create(null)`. Contexts, scopes, labels and private names are stacks. Differences are listed here.

## All ports

- acorn tests keywords, reserved words and Unicode property names with cached expressions such as `^(?:break|case|..)$`. All nine ports have a set of words in each of these places, so the tests also work in languages without a standard regular expression engine.
- A keyword is found in two steps, as in acorn: the test, then a map from the word to its token.
- Tokens, nodes, literals and scopes are enums, variants, sealed classes or records in place of objects with string types.
- The ports have no `catchStackOverflow`. `libraries/acorn/restricted.mjs` is acorn without it, for comparison.
- Arguments and parameters are lists of nodes, while array elements may be holes. The parsers of both lists are generic, or add to the caller's list (Kotlin, Dart), so that no list is copied. Kotlin and Dart keep call arguments in the type with holes.
- `toAssignable` changes a node's type in place in acorn. Rust and Go change the node in place too. The others build a new node, and all of these but Scala.js build a new parameter list for an arrow function.
- The start of a node is an offset and a line position, two variables in acorn. Kotlin, Dart and Scala.js have two variables, Elm keeps the token. Rust, ReScript, Melange, jsoo and Go have one `mark` with both, which allocates an object for each expression level in the last four.
- Before ES2025, acorn stores no branch with a group name, and neither do the ports. The rule for duplicate names is acorn's `BranchID.separatedFrom` with its marks. Elm has the ids of the branches around a group instead of marks.

The OCaml ports use standard balanced `Set` trees for words. Elm uses ordered sets as well. Other ports use hash sets. Go uses `regexp` for the look-ahead expressions.

## Text

- JavaScript strings are UTF-16. ReScript, Melange, Scala.js, Kotlin, Dart and Elm use them as they are.
- Rust, jsoo and GopherJS have UTF-8 strings. They copy each source, parse with byte offsets and turn every offset that leaves the parser into UTF-16 units through a table with an entry for each character outside ASCII and a binary search. Lone surrogates from escapes are stored as three bytes (jsoo, Go) or as UTF-16 (Rust).

## Regular expressions

- acorn looks ahead with expressions for white space and comments, string literals and line breaks, and tests BMP identifier characters with character classes. Kotlin, Scala.js, Dart, ReScript, Melange and Go use their own expressions for the look-ahead. Rust, jsoo and Elm scan by hand, because their standard libraries have none.
- For identifier characters the first five use the expressions too. Go uses `unicode.RangeTable`, its type for character classes. Rust, jsoo and Elm search the same ranges.
- Whether the host accepts a literal is asked with `new RegExp`, as acorn does.

## Per language

- **Rust**: maps have no order, so an undefined export holds the number of the place where it was noted. The same goes for jsoo, Melange and Go.
- **jsoo and Melange** share all modules except `host`, `identifier_class`, `identifier_ranges`, `json`, `lookahead`, `offsets`, `text` and the entry.
- **jsoo and Melange**: the lists in the AST are OCaml's linked lists. They are built from the end and reversed.
- **Melange** reads numbers with `Js.Float.fromString` to avoid constructing a JavaScript error for each parse. js_of_ocaml uses `float_of_string`.
- **jsoo, Melange, ReScript**: modules cannot depend on each other in a cycle, so four entry points of the grammar are functions in the parser state.
- **GopherJS**: a call through an interface or a function value makes all its callers resumable functions, which are several times slower. Nodes are therefore a struct with a data interface that is only switched on, and the parser takes no closures. Positions are pointers, because GopherJS copies struct values.

## Elm (hybrid)

Elm decodes the input, parses, walks the AST and encodes the result. `js/index.js` passes the input in and the result out, and tries the regular expression literals.

- There is no mutation. The state is passed along, and each step returns a new one. Records that change with every token are written out in full, because Elm copies `{ r | x = .. }` field by field.
- Lists are linked. Stacks have the innermost entry first, and scope lists the newest name first.
- The expressions, functions, classes and statements are one module, because Elm permits no import cycles.
- Elm cannot run `new RegExp`. All literals of a request are sent to the host after parsing, where acorn tries each one as it reads it.
- Elm has no `BigInt`. The decimal digits of a literal are computed in Elm.
- Elm cannot search a string from an offset, so `indexOf(.., from)` is a loop.
- `await` cannot name a variable or a field of a record alias. Elm writes it into the JavaScript as it is, and the build makes that a module, where the word is reserved.

## String conversion in js_of_ocaml

- The js_of_ocaml port converts text that begins with U+FEFF one UTF-16 unit at a time, as it does for unpaired surrogates. This keeps the runtime decoder from consuming the first character.

js_of_ocaml uses `Hashtbl.Make (String)` (`string_table.ml`) for tables by text, like its other ports here; Melange uses the generic `Hashtbl`.
