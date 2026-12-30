(* Text in UTF-16: a Melange string is a JavaScript string. *)
type t = string

let of_string (text : string) : t = text
let to_string (text : t) : string = text
let empty = ""
let space = " "
let underscore = "_"
let true_ = "true"
let undefined = "undefined"
let is_empty text = text = ""
let equal : t -> t -> bool = String.equal
let length = String.length
let lower = Js.String.toLowerCase
let trim = Js.String.trim
let char_at text index = Js.String.charAt ~index text
let index_from text search start = Js.String.indexOf ~search ~start text
let slice text start end_ = Js.String.slice ~start ~end_ text
let includes text search = Js.String.includes ~search text
let split sep text = Array.to_list (Js.String.split ~sep text)
let concat parts = String.concat "" parts
let join sep parts = Js.Array.join ~sep parts

external array_of : t -> t array = "from" [@@mel.scope "Array"]

(* The characters, which can be two units long. *)
let characters text = Array.to_list (array_of text)
let gap = [%re {|/[\\\/_+.#"@\[\(\{&]/|}]
let gaps = [%re {|/[\\\/_+.#"@\[\(\{&]/g|}]
let blank = [%re "/[\\s-]/"]
let blanks = [%re "/[\\s-]/g"]
let count regexp text = Option.fold (Js.String.match_ ~regexp text) ~none:0 ~some:Array.length
let is_gap text = Js.Re.test ~str:text gap
let is_space text = Js.Re.test ~str:text blank
let count_gaps = count gaps
let count_spaces = count blanks
let blank_spaces text = Js.String.replaceByRe ~regexp:blanks ~replacement:" " text
let fixed value ~digits = Js.Float.toFixed ~digits value
