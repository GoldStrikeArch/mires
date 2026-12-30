// Names that the escape `\p` accepts, by edition.

let words = ReservedWords.ofText
let byEdition = names => names->Array.map(((ecmaVersion, names)) => (ecmaVersion, words(names)))
let generalCategories = words(UnicodeTables.generalCategories)
let binary = byEdition(UnicodeTables.binaryProperties)
let ofStrings = words(UnicodeTables.propertiesOfStrings)
let scripts = byEdition(UnicodeTables.scripts)

// Whether an edition up to `ecmaVersion` added the name.
let isKnown = (~ecmaVersion, editions, name) =>
  editions->Array.some(((addedIn, names)) => addedIn <= ecmaVersion && names->Set.has(name))

let isBinary = (~ecmaVersion, name) =>
  generalCategories->Set.has(name) || isKnown(~ecmaVersion, binary, name)

let isOfStrings = (~ecmaVersion, name) => ecmaVersion >= 14 && ofStrings->Set.has(name)

// Whether `value` belongs to the property `name`, or None if there is no such property.
let hasValue = (~ecmaVersion, name, value) =>
  switch name {
  | "General_Category" | "gc" => Some(generalCategories->Set.has(value))
  | "Script" | "sc" | "Script_Extensions" | "scx" => Some(isKnown(~ecmaVersion, scripts, value))
  | _ => None
  }
