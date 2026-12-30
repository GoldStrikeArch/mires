(* What differs between Melange and js_of_ocaml below the boundary. *)

let hypot = Float.hypot

(* A string is UTF-8 here. A character outside the BMP is two UTF-16 units. *)
let fold_utf16 f seed text =
  let rec go seed i =
    if i >= String.length text then seed
    else
      let decoded = String.get_utf_8_uchar text i in
      let code = Uchar.to_int (Uchar.utf_decode_uchar decoded) in
      let next = i + Uchar.utf_decode_length decoded in
      if code < 0x10000 then go (f seed code) next
      else
        let offset = code - 0x10000 in
        go (f (f seed (0xd800 lor (offset lsr 10))) (0xdc00 lor (offset land 0x3ff))) next
  in
  go seed 0
