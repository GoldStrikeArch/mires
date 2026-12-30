// What a schema is made from.

type whitespace = Pre | Normal

/** An attribute without a default is required. `validate` holds the allowed type names, separated
    by `|`. */
type attribute = {default?: JSON.t, validate?: string}

type node = {
  content?: string,
  marks?: string,
  group?: string,
  inline?: bool,
  atom?: bool,
  attrs?: dict<attribute>,
  code?: bool,
  whitespace?: whitespace,
  definingAsContext?: bool,
  definingForContent?: bool,
  defining?: bool,
  isolating?: bool,
  linebreakReplacement?: bool,
}

type mark = {
  attrs?: dict<attribute>,
  inclusive?: bool,
  excludes?: string,
  group?: string,
}

let groups = group => group->Option.getOr("")->String.split(" ")
