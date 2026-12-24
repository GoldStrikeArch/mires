(* Byte arrays: [Uint8Array] and [DataView]. *)

type t = Js.Typed_array.Uint8Array.t
type buffer = Js.Typed_array.ArrayBuffer.t

external create : int -> t = "Uint8Array" [@@mel.new]
external of_array : int array -> t = "Uint8Array" [@@mel.new]
external view : buffer -> int -> int -> t = "Uint8Array" [@@mel.new]
external length : t -> int = "length" [@@mel.get]
external buffer : t -> buffer = "buffer" [@@mel.get]
external offset : t -> int = "byteOffset" [@@mel.get]
external get : t -> int -> int = "" [@@mel.get_index]
external set : t -> int -> int -> unit = "" [@@mel.set_index]
external blit : t -> t -> int -> unit = "set" [@@mel.send]
external sub : t -> int -> int -> t = "subarray" [@@mel.send]

module View = struct
  type t

  external create : buffer -> int -> int -> t = "DataView" [@@mel.new]
  external get_float32 : t -> int -> bool -> float = "getFloat32" [@@mel.send]
  external get_float64 : t -> int -> bool -> float = "getFloat64" [@@mel.send]
  external set_float32 : t -> int -> float -> bool -> unit = "setFloat32" [@@mel.send]
  external set_float64 : t -> int -> float -> bool -> unit = "setFloat64" [@@mel.send]
end
