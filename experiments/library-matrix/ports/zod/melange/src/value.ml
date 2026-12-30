(* The untyped JavaScript values Zod reads and builds, and the host functions it calls on them. *)

type t

type view =
  | Undefined
  | Null
  | Boolean of bool
  | Number of float
  | String of string
  | Array of t array
  | Object of t Js.Dict.t
  (* Only from a name an input object inherits, such as [toString]. *)
  | Function

external of_bool : bool -> t = "%identity"
external of_float : float -> t = "%identity"
external of_string : string -> t = "%identity"
external of_array : t array -> t = "%identity"
external of_dict : t Js.Dict.t -> t = "%identity"
external of_null : t Js.null -> t = "%identity"
external of_undefined : t Js.undefined -> t = "%identity"
external to_bool : t -> bool = "%identity"
external to_float : t -> float = "%identity"
external to_string : t -> string = "%identity"
external to_array : t -> t array = "%identity"
external to_dict : t -> t Js.Dict.t = "%identity"

let null = of_null Js.null
let undefined = of_undefined Js.undefined
let of_int number = of_float (float_of_int number)

let view value =
  match Js.typeof value with
  | "string" -> String (to_string value)
  | "number" -> Number (to_float value)
  | "boolean" -> Boolean (to_bool value)
  | "undefined" -> Undefined
  | "function" -> Function
  | _ ->
      if value == null then Null
      else if Js.Array.isArray value then Array (to_array value)
      else Object (to_dict value)

external raw_length : t -> t = "length" [@@mel.get]

(* [length] of any value that has one, which need not be a number. *)
let length_of value =
  match view value with
  | Undefined | Null -> None
  | _ -> ( match view (raw_length value) with Undefined -> None | _ -> Some (raw_length value))

external as_text : t -> string = "String"
external as_number : t -> float = "Number"
external as_boolean : t -> bool = "Boolean"
external number_text : float -> string = "String"
external can_parse_url : string -> bool = "canParse" [@@mel.scope "URL"]
external regexp : string -> ?flags:string -> unit -> Js.Re.t = "RegExp" [@@mel.new]
external pattern_text : Js.Re.t -> string = "String"
external path_json : t array -> string = "stringify" [@@mel.scope "JSON"]
external array_of_length : int -> t array = "Array" [@@mel.new]
external set_length : t array -> int -> unit = "length" [@@mel.set]
external new_object : unit -> t Js.Dict.t = "Object" [@@mel.new]
external assign : t Js.Dict.t -> t Js.Dict.t -> t Js.Dict.t = "assign" [@@mel.scope "Object"]
external prototype_of : t Js.Dict.t -> t = "getPrototypeOf" [@@mel.scope "Object"]
external own_keys : t Js.Dict.t -> string array = "ownKeys" [@@mel.scope "Reflect"]

external is_enumerable : t Js.Dict.t -> string -> bool = "call"
[@@mel.scope "Object", "prototype", "propertyIsEnumerable"]

external has_own : t Js.Dict.t -> string -> bool = "call"
[@@mel.scope "Object", "prototype", "hasOwnProperty"]

external has : t Js.Dict.t -> string -> bool = "has" [@@mel.scope "Reflect"]

(* What [value.constructor] can be: a class, or whatever the input holds under that name. *)
type constructor

external constructor : t Js.Dict.t -> constructor = "constructor" [@@mel.get]
external prototype : constructor -> t = "prototype" [@@mel.get]
external class_name : constructor -> string = "name" [@@mel.get]

let is_function constructor = String.equal (Js.typeof constructor) "function"

(* Zod's [isPlainObject]: not an instance of a class. *)
let is_plain_object fields =
  let constructor = constructor fields in
  (not (is_function constructor))
  ||
  match view (prototype constructor) with
  | Object prototype -> has_own prototype "isPrototypeOf"
  | _ -> false

(* Zod's [shallowClone], for the values a default can have here. *)
let shallow_clone value =
  match view value with
  | Object fields when is_plain_object fields -> of_dict (assign (new_object ()) fields)
  | Array items -> of_array (Js.Array.copy items)
  | _ -> value
