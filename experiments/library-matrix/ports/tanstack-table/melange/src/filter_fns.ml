(* The built-in filter functions with their resolvers. *)

type value = Search of string | Range of { min : float; max : float }

(* Whether a filter with this value does nothing and is not kept in the state. *)
let auto_remove = function Search text -> String.equal text "" | Range _ -> false

(* Normalises a filter value once, before any row is tested. *)
let resolve_filter_value (filter_fn : Row.filter_fn) value =
  match (filter_fn, value) with
  | In_number_range, Range { min; max } ->
      let min = if Float.is_nan min then Float.neg_infinity else min in
      let max = if Float.is_nan max then Float.infinity else max in
      if min > max then Range { min = max; max = min } else Range { min; max }
  | In_number_range, Search _ | _, Range _ -> value
  | _, Search text -> Search (Text.lowercase text)

(* Whether the lower-case text of a value passes [test]; an undefined value never does. *)
let[@inline] test_text (value : Cell.t) test =
  match value with
  | Undefined | Unset -> false
  | value -> test (Text.lowercase (Cell.to_string value))

let test (filter_fn : Row.filter_fn) row column filter_value =
  let value = Row.get_value row column in
  match filter_value with
  | Range { min; max } -> (
      match (filter_fn, value) with
      | In_number_range, Number number ->
          (not (Float.is_nan number)) && number >= min && number <= max
      | _ -> false)
  | Search search -> (
      match filter_fn with
      | Includes_string -> test_text value (fun text -> Text.includes text search)
      | Starts_with -> test_text value (fun text -> Text.starts_with text search)
      | Equals_string -> test_text value (fun text -> String.equal text search)
      | In_number_range -> false)
