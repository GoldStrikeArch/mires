(* The characters outside ASCII that identifiers and white space consist of. *)

let is_in_ranges code ranges =
  let rec search low high =
    low < high
    &&
    let middle = (low + high) / 2 in
    let first, last = ranges.(middle) in
    if code < first then search low middle else code <= last || search (middle + 1) high
  in
  search 0 (Array.length ranges)

let is_start code = is_in_ranges code Identifier_ranges.start
let is_part code = is_in_ranges code Identifier_ranges.part

(* The characters of [\s] in a JavaScript regular expression. *)
let is_white_space code =
  (code >= 9 && code <= 13)
  || code = 32
  || code >= 0xa0
     &&
     match code with
     | 0xa0 | 0x1680 | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000 | 0xfeff -> true
     | _ -> code >= 0x2000 && code <= 0x200a
