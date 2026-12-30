(* The js_of_ocaml side of the host interface. Text stays in JavaScript strings, since OCaml strings hold bytes. *)

module Js = Js_of_ocaml.Js
module Typed_array = Js_of_ocaml.Typed_array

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

(** What [Typed_array.typedArray] lacks. *)
class type ['array] ranges = object
  method slice : int -> int -> 'array Js.t Js.meth
  method fill : int -> int -> int -> unit Js.meth
end

module U8 = struct
  type t = Typed_array.uint8Array Js.t

  let ranges (array : t) : Typed_array.uint8Array ranges Js.t = Js.Unsafe.coerce array
  let create length : t = new%js Typed_array.uint8Array length
  let length (array : t) = array##.length
  let get (array : t) (index : int) : int = Js.Unsafe.get array index
  let set (array : t) (index : int) (value : int) = Js.Unsafe.set array index value
  let view (array : t) first last : t = array##subarray first last
  let copy array length : t = (ranges array)##slice 0 length
  let blit (source : t) (target : t) position = target##set_fromTypedArray source position
  let fill array value first last = (ranges array)##fill value first last
end

module I32 = struct
  type t = Typed_array.int32Array Js.t

  let ranges (array : t) : Typed_array.int32Array ranges Js.t = Js.Unsafe.coerce array
  let create length : t = new%js Typed_array.int32Array length
  let length (array : t) = array##.length
  let get (array : t) (index : int) : int = Js.Unsafe.get array index
  let set (array : t) (index : int) (value : int) = Js.Unsafe.set array index value
  let view (array : t) first last : t = array##subarray first last
  let copy array length : t = (ranges array)##slice 0 length
  let blit (source : t) (target : t) position = target##set_fromTypedArray source position
  let fill array value first last = (ranges array)##fill value first last
end

module Text = struct
  type t = Js.js_string Js.t

  (** Methods of strings and of [String] that [Js] does not type or types with floats and options. *)
  class type code_points = object
    method charCodeAt : int -> int Js.meth
    method codePointAt : int -> int Js.meth
  end

  class type string_constructor = object
    method fromCodePoint : int -> t Js.meth
  end

  let string_constructor : string_constructor Js.t = Js.Unsafe.global##._String
  let code_points (text : t) : code_points Js.t = Js.Unsafe.coerce text
  let empty = Js.string ""
  let of_string = Js.string
  let to_string = Js.to_string
  let of_codepoint codepoint = string_constructor##fromCodePoint codepoint
  let length (text : t) = text##.length
  let unit_at text index = (code_points text)##charCodeAt index
  let codepoint_at text index = (code_points text)##codePointAt index
  let append (a : t) (b : t) = a##concat b
  let sub (text : t) position length = text##slice position (position + length)

  (** The structural comparison of js_of_ocaml compares JavaScript strings by their code units. *)
  let compare (a : t) (b : t) = Stdlib.compare a b

  let trim (text : t) = text##trim

  let index_opt (text : t) char =
    match text##indexOf (Js.string (String.make 1 char)) with -1 -> None | index -> Some index

  let split_on_char char (text : t) =
    Array.to_list (Js.to_array (Js.str_array (text##split (Js.string (String.make 1 char)))))

  let starts_with ~prefix text = compare (sub text 0 (String.length prefix)) (Js.string prefix) = 0
end

module Input = struct
  class type input = object
    method cols : int Js.readonly_prop
    method rows : int Js.readonly_prop
    method scrollback : int Js.readonly_prop
    method reflowCursorLine : bool Js.t Js.readonly_prop
    method encoding : Js.js_string Js.t Js.readonly_prop
    method writes : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
    method split : int Js.readonly_prop
    method repeat : int Js.readonly_prop
    method sizes : int Js.js_array Js.t Js.js_array Js.t Js.readonly_prop
    method salt : int Js.readonly_prop
    method schedule : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
    method bytes : int Js.readonly_prop
    method chunk : int Js.readonly_prop
    method resizeEvery : int Js.readonly_prop
    method detail : bool Js.t Js.readonly_prop
  end

  type t = input Js.t

  let cols (input : t) = input##.cols
  let rows (input : t) = input##.rows
  let scrollback (input : t) = input##.scrollback
  let reflow_cursor_line (input : t) = Js.to_bool input##.reflowCursorLine
  let encoding (input : t) = Js.to_string input##.encoding
  let writes (input : t) = Js.to_array input##.writes
  let split (input : t) = input##.split
  let repeat (input : t) = input##.repeat

  let sizes (input : t) =
    let pair size = match Js.to_array size with [| cols; rows |] -> (cols, rows) | _ -> invalid_arg "sizes" in
    Array.map pair (Js.to_array input##.sizes)

  let salt (input : t) = input##.salt
  let schedule (input : t) = Array.map Js.to_string (Js.to_array input##.schedule)
  let bytes (input : t) = input##.bytes
  let chunk (input : t) = input##.chunk
  let resize_every (input : t) = input##.resizeEvery
  let detail (input : t) = Js.to_bool input##.detail
end

module Result = struct
  type t = Js.Unsafe.any

  let int (value : int) = Js.Unsafe.inject value
  let bool value = Js.Unsafe.inject (Js.bool value)
  let text (value : Text.t) = Js.Unsafe.inject value
  let array values = Js.Unsafe.inject (Js.array (Array.of_list values))
  let obj fields : t = Js.Unsafe.obj (Array.of_list fields)
end
