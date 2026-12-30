(* Names that the escape [\p] accepts, by edition. *)

let by_edition = List.map (fun (ecma_version, names) -> (ecma_version, Word_set.of_text names))
let general_categories = Word_set.of_text Unicode_tables.general_categories
let binary = by_edition Unicode_tables.binary_properties
let of_strings = Word_set.of_text Unicode_tables.properties_of_strings
let scripts = by_edition Unicode_tables.scripts

(* Whether an edition up to [ecma_version] added the name. *)
let is_known ~ecma_version editions name =
  List.exists (fun (added_in, names) -> added_in <= ecma_version && Word_set.mem name names) editions

let is_binary ~ecma_version name = Word_set.mem name general_categories || is_known ~ecma_version binary name
let is_of_strings ~ecma_version name = ecma_version >= 14 && Word_set.mem name of_strings

(* Whether [value] belongs to the property [name], or None if there is no such property. *)
let has_value ~ecma_version name value =
  match name with
  | "General_Category" | "gc" -> Some (Word_set.mem value general_categories)
  | "Script" | "sc" | "Script_Extensions" | "scx" -> Some (is_known ~ecma_version scripts value)
  | _ -> None
