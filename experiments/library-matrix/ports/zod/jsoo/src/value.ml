(* The untyped JavaScript values Zod reads and builds, and the host functions it calls on them. *)

open Js_of_ocaml

type t = Js.Unsafe.any

(* Text from the caller. It stays a JavaScript string, because OCaml's strings are bytes. *)
type text = Js.js_string Js.t

(* An object that is read by key. *)
type fields

type view =
  | Undefined
  | Null
  | Boolean of bool
  | Number of float
  | String of text
  | Array of t Js.js_array Js.t
  | Object of fields Js.t
  (* Only from a name an input object inherits, such as [toString]. *)
  | Function

let of_bool flag : t = Js.Unsafe.inject (Js.bool flag)
let of_float number : t = Js.Unsafe.inject (Js.number_of_float number)
let of_int number = of_float (float_of_int number)
let of_text (text : text) : t = Js.Unsafe.inject text

(* Js.string decodes a leading U+FEFF as a BOM. Keep it inside the decoded text. *)
let js_string text =
  if String.starts_with ~prefix:"\u{FEFF}" text then (Js.string (" " ^ text))##substring_toEnd 1
  else Js.string text

let of_string text = of_text (js_string text)
let of_array (items : t Js.js_array Js.t) : t = Js.Unsafe.inject items
let of_fields (fields : fields Js.t) : t = Js.Unsafe.inject fields
let null : t = Js.Unsafe.inject Js.null
let undefined : t = Js.Unsafe.inject Js.undefined

(* Methods that the bindings of js_of_ocaml lack. *)
class type text_methods = object
  method startsWith : text -> bool Js.t Js.meth
  method endsWith : text -> bool Js.t Js.meth
end

class type array_methods = object
  method indexOf : t -> int Js.meth
end

class type array_constructor = object
  method isArray : t -> bool Js.t Js.meth
end

class type object_constructor = object
  method assign : fields Js.t -> fields Js.t -> fields Js.t Js.meth
  method getPrototypeOf : fields Js.t -> t Js.meth
end

class type reflect = object
  method has : fields Js.t -> text -> bool Js.t Js.meth
  method ownKeys : fields Js.t -> text Js.js_array Js.t Js.meth
end

class type url_constructor = object
  method canParse : text -> bool Js.t Js.meth
end

(* The methods every plain object inherits, called on any object. *)
class type object_method = object
  method call : fields Js.t -> text -> bool Js.t Js.meth
end

let array_constructor : array_constructor Js.t = Js.Unsafe.global##._Array
let object_constructor : object_constructor Js.t = Js.Unsafe.global##._Object
let reflect : reflect Js.t = Js.Unsafe.global##._Reflect
let url_constructor : url_constructor Js.t = Js.Unsafe.global##._URL
let object_prototype = Js.Unsafe.global##._Object##.prototype
let has_own_property : object_method Js.t = object_prototype##.hasOwnProperty
let property_is_enumerable : object_method Js.t = object_prototype##.propertyIsEnumerable

let view (value : t) =
  let kind = Js.typeof value in
  if kind == Js.string "string" then String (Js.Unsafe.coerce value)
  else if kind == Js.string "number" then Number (Js.float_of_number (Js.Unsafe.coerce value))
  else if kind == Js.string "boolean" then Boolean (Js.to_bool (Js.Unsafe.coerce value))
  else if kind == Js.string "undefined" then Undefined
  else if kind == Js.string "function" then Function
  else if value == null then Null
  else if Js.to_bool (array_constructor##isArray value) then Array (Js.Unsafe.coerce value)
  else Object (Js.Unsafe.coerce value)

let get (fields : fields Js.t) (key : text) : t = Js.Unsafe.get fields key
let set (fields : fields Js.t) (key : text) (value : t) = Js.Unsafe.set fields key value
let item (items : t Js.js_array Js.t) (index : int) : t = Js.Unsafe.get items index

(* [length] of any value that has one, which need not be a number. *)
let length_of (value : t) : t option =
  match view value with
  | Undefined | Null -> None
  | _ ->
      let length : t = Js.Unsafe.get value (Js.string "length") in
      if length == undefined then None else Some length

let new_object () : fields Js.t = Js.Unsafe.obj [||]
let keys (fields : fields Js.t) = Js.to_array (Js.object_keys fields)
let own_keys fields = Js.to_array (reflect##ownKeys fields)
let has fields key = Js.to_bool (reflect##has fields key)
let has_own fields key = Js.to_bool (has_own_property##call fields key)
let is_enumerable fields key = Js.to_bool (property_is_enumerable##call fields key)
let prototype_of fields = object_constructor##getPrototypeOf fields

let global_function name (value : t) = Js.Unsafe.fun_call (Js.Unsafe.get Js.Unsafe.global name) [| value |]
let as_text : t -> text = global_function (Js.string "String")
let as_number value = Js.float_of_number (global_function (Js.string "Number") value)
let as_boolean value = Js.to_bool (global_function (Js.string "Boolean") value)
let number_text number = (Js.number_of_float number)##toString
let regexp source flags = new%js Js.regExp_withFlags source flags
let pattern_text (pattern : Js.regExp Js.t) = as_text (Js.Unsafe.inject pattern)
let test (pattern : Js.regExp Js.t) text = Js.to_bool (pattern##test text)
let round number = Js.to_float (Js.math##round (Js.float number))
let starts_with (text : text) prefix =
  let text : text_methods Js.t = Js.Unsafe.coerce text in
  Js.to_bool (text##startsWith prefix)

let ends_with (text : text) suffix =
  let text : text_methods Js.t = Js.Unsafe.coerce text in
  Js.to_bool (text##endsWith suffix)

let index_of (items : t Js.js_array Js.t) value =
  let items : array_methods Js.t = Js.Unsafe.coerce items in
  items##indexOf value

let can_parse_url text = Js.to_bool (url_constructor##canParse text)

(* Zod's [isPlainObject]: not an instance of a class. *)
let is_plain_object fields =
  match view (get fields (Js.string "constructor")) with
  | Function -> (
      let constructor : fields Js.t = Js.Unsafe.get fields (Js.string "constructor") in
      match view (get constructor (Js.string "prototype")) with
      | Object prototype -> has_own prototype (Js.string "isPrototypeOf")
      | _ -> false)
  | _ -> true

(* The name of the class of an object that is not a plain one. *)
let class_name fields =
  match view (get fields (Js.string "constructor")) with
  | Function when prototype_of fields != prototype_of (new_object ()) ->
      let constructor : fields Js.t = Js.Unsafe.get fields (Js.string "constructor") in
      Some (as_text (get constructor (Js.string "name")))
  | _ -> None

(* Zod's [shallowClone], for the values a default can have here. *)
let shallow_clone value =
  match view value with
  | Object fields when is_plain_object fields -> of_fields (object_constructor##assign (new_object ()) fields)
  | Array items -> of_array (items##slice_end 0)
  | _ -> value
