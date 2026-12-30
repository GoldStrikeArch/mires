// The word lists that acorn tests with regular expressions, as sets.

let ofText = text => Set.fromArray(text->String.split(" "))

let es5Keywords = ofText(
  "break case catch continue debugger default do else finally for function if return switch throw try var while with null true false instanceof typeof void delete new in this",
)
let es5ModuleKeywords = es5Keywords->Set.union(ofText("export import"))
let es6Keywords = es5Keywords->Set.union(ofText("const class extends export import super"))

let keywords = (~ecmaVersion, ~inModule) =>
  if ecmaVersion >= 6 {
    es6Keywords
  } else if inModule {
    es5ModuleKeywords
  } else {
    es5Keywords
  }

// Words that cannot name a variable although they are no keywords of the edition.
type t = {
  sloppy: Set.t<string>,
  strict: Set.t<string>,
  /** The words that strict mode forbids to bind or assign to. */
  strictBind: Set.t<string>,
}

let make = (~ecmaVersion, ~inModule) => {
  let sloppy = if ecmaVersion < 5 {
    // acorn allows reserved words in ES3 unless it is told otherwise.
    Set.make()
  } else if ecmaVersion == 5 {
    ofText("class enum extends super const export import")
  } else {
    ofText("enum")
  }
  if inModule && ecmaVersion >= 5 {
    sloppy->Set.add("await")
  }
  let strict =
    sloppy->Set.union(
      ofText("implements interface let package private protected public static yield"),
    )
  {sloppy, strict, strictBind: strict->Set.union(ofText("eval arguments"))}
}

let has = (words, ~strict, name) => (strict ? words.strict : words.sloppy)->Set.has(name)
