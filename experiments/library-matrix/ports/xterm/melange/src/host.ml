(* The Melange side of the host interface: typed bindings to JavaScript. Melange strings are JavaScript strings. *)

module type INT_ARRAY = sig
  type t

  val create : int -> t
  val length : t -> int
  val get : t -> int -> int
  val set : t -> int -> int -> unit
  val view : t -> int -> int -> t
  val copy : t -> int -> t
  val blit : t -> t -> int -> unit
  val fill : t -> int -> int -> int -> unit
end

module U8 = struct
  type t = Js.Typed_array.Uint8Array.t

  external create : int -> t = "Uint8Array" [@@mel.new]
  external length : t -> int = "length" [@@mel.get]
  external get : t -> int -> int = "" [@@mel.get_index]
  external set : t -> int -> int -> unit = "" [@@mel.set_index]
  external view : t -> int -> int -> t = "subarray" [@@mel.send]
  external slice : t -> int -> int -> t = "slice" [@@mel.send]
  external set_from : t -> t -> int -> unit = "set" [@@mel.send]
  external fill : t -> int -> int -> int -> unit = "fill" [@@mel.send]

  let copy array length = slice array 0 length
  let blit source target position = set_from target source position
end

module I32 = struct
  type t = Js.Typed_array.Int32Array.t

  external create : int -> t = "Int32Array" [@@mel.new]
  external length : t -> int = "length" [@@mel.get]
  external get : t -> int -> int = "" [@@mel.get_index]
  external set : t -> int -> int -> unit = "" [@@mel.set_index]
  external view : t -> int -> int -> t = "subarray" [@@mel.send]
  external slice : t -> int -> int -> t = "slice" [@@mel.send]
  external set_from : t -> t -> int -> unit = "set" [@@mel.send]
  external fill : t -> int -> int -> int -> unit = "fill" [@@mel.send]

  let copy array length = slice array 0 length
  let blit source target position = set_from target source position
end

module Text = struct
  type t = string

  external of_codepoint : int -> t = "fromCodePoint" [@@mel.scope "String"]
  external unit_at : t -> int -> int = "charCodeAt" [@@mel.send]
  external codepoint_at : t -> int -> int = "codePointAt" [@@mel.send]

  let empty = ""
  let of_string text = text
  let to_string text = text
  let length = String.length
  let append = ( ^ )
  let sub text position length = Js.String.slice ~start:position ~end_:(position + length) text
  let compare = String.compare
  let trim text = Js.String.trim text

  let index_opt text char =
    match Js.String.indexOf ~search:(String.make 1 char) text with -1 -> None | index -> Some index

  let split_on_char char text = Array.to_list (Js.String.split ~sep:(String.make 1 char) text)
  let starts_with ~prefix text = Js.String.startsWith ~prefix text
end

module Input = struct
  type t =
    < cols : int
    ; rows : int
    ; scrollback : int
    ; reflowCursorLine : bool
    ; encoding : string
    ; writes : string array
    ; split : int
    ; repeat : int
    ; sizes : (int * int) array
    ; salt : int
    ; schedule : string array
    ; bytes : int
    ; chunk : int
    ; resizeEvery : int
    ; detail : bool >
    Js.t

  let cols (input : t) = input##cols
  let rows (input : t) = input##rows
  let scrollback (input : t) = input##scrollback
  let reflow_cursor_line (input : t) = input##reflowCursorLine
  let encoding (input : t) = input##encoding
  let writes (input : t) = input##writes
  let split (input : t) = input##split
  let repeat (input : t) = input##repeat
  let sizes (input : t) = input##sizes
  let salt (input : t) = input##salt
  let schedule (input : t) = input##schedule
  let bytes (input : t) = input##bytes
  let chunk (input : t) = input##chunk
  let resize_every (input : t) = input##resizeEvery
  let detail (input : t) = input##detail
end

module Result = struct
  type t

  external int : int -> t = "%identity"
  external bool : bool -> t = "%identity"
  external text : Text.t -> t = "%identity"
  external of_array : t array -> t = "%identity"
  external of_dict : t Js.Dict.t -> t = "%identity"

  let array values = of_array (Array.of_list values)
  let obj fields = of_dict (Js.Dict.fromList fields)
end
