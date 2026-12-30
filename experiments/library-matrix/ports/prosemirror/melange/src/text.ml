(* Text that positions count into, in UTF-16 units. The strings of Melange are JS strings. *)

type t = string

let empty = ""

external of_string : string -> t = "%identity"
external to_string : t -> string = "%identity"
external of_unit : int -> t = "String.fromCharCode"
external length : t -> int = "length" [@@mel.get]
external unit_at : t -> int -> int = "charCodeAt" [@@mel.send]
external slice : t -> int -> int -> t = "slice" [@@mel.send]
external quote : t -> t = "JSON.stringify"

let equal = String.equal
let append = ( ^ )
external join : t array -> t -> t = "join" [@@mel.send]

let concat separator texts = join texts separator
let is_empty text = length text = 0
let is_high_surrogate unit = unit land 0xfc00 = 0xd800
let is_low_surrogate unit = unit land 0xfc00 = 0xdc00
