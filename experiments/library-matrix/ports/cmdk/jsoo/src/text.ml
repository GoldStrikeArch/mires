(* Text in UTF-16: scores, hashes and the DOM count its units. *)
open Js_of_ocaml

type t = Js.js_string Js.t

let of_string = Js.string
let to_string = Js.to_string
let empty = of_string ""
let space = of_string " "
let underscore = of_string "_"
let true_ = of_string "true"
let undefined = of_string "undefined"
let is_empty (text : t) = text##.length = 0
let equal (a : t) (b : t) = Js.strict_equals a b
let length (text : t) = text##.length
let lower (text : t) : t = text##toLowerCase
let trim (text : t) : t = text##trim
let char_at (text : t) index : t = text##charAt index
let index_from (text : t) (search : t) start = text##indexOf_from search start
let slice (text : t) start stop : t = text##slice start stop
let includes text search = index_from text search 0 >= 0
let split (separator : t) (text : t) = Array.to_list (Js.to_array (Js.str_array (text##split separator)))
let join (separator : t) parts : t = (Js.array parts)##join separator
let concat parts = join empty (Array.of_list parts)

(* The characters, which can be two units long. *)
let characters (text : t) =
  let rec collect index =
    if index >= length text then []
    else
      let unit = int_of_float (Js.to_float (text##charCodeAt index)) in
      let stop = index + if unit >= 0xd800 && unit < 0xdc00 then 2 else 1 in
      slice text index stop :: collect stop
  in
  collect 0

let regexp flags source = new%js Js.regExp_withFlags (Js.string source) (Js.string flags)
let gap = regexp "" {|[\\\/_+.#"@\[\(\{&]|}
let gaps = regexp "g" {|[\\\/_+.#"@\[\(\{&]|}
let blank = regexp "" {|[\s-]|}
let blanks = regexp "g" {|[\s-]|}
let test (regexp : Js.regExp Js.t) text = Js.to_bool (regexp##test text)

let count (regexp : Js.regExp Js.t) (text : t) =
  Js.Opt.case (text##_match regexp) (fun () -> 0) (fun found -> (Js.str_array (Js.Unsafe.coerce found))##.length)

let is_gap = test gap
let is_space = test blank
let count_gaps = count gaps
let count_spaces = count blanks
let blank_spaces (text : t) : t = text##replace blanks space
let fixed value ~digits = Printf.sprintf "%.*f" digits value
