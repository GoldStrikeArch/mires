(* The characters outside ASCII that identifiers and white space consist of. *)

let start_class = Js.Re.fromString ("[" ^ Identifier_ranges.start ^ "]")
let part_class = Js.Re.fromString ("[" ^ Identifier_ranges.start ^ Identifier_ranges.continue ^ "]")
let white_space = [%re "/[\\u1680\\u2000-\\u200a\\u202f\\u205f\\u3000\\ufeff]/"]
let is_in_class regexp code = Js.Re.test ~str:(Js.String.fromCharCode code) regexp
let is_start = is_in_class start_class
let is_part = is_in_class part_class
let is_white_space = is_in_class white_space
