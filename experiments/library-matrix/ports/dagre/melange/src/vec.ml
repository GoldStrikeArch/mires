(* The growable array of the port: a JS array, through typed externals. [get] and [set] are
   unchecked: every caller's index is bounded by [length]. *)

type 'a t = 'a array

external create : unit -> 'a t = "Array" [@@mel.new]
external length : 'a t -> int = "length" [@@mel.get]
external get : 'a t -> int -> 'a = "%array_unsafe_get"
external set : 'a t -> int -> 'a -> unit = "%array_unsafe_set"

(* [v[i] = x], where [i] may lie past the end. [hole] stands for skipped elements in the
   js_of_ocaml version of this module; a JS array has real holes. *)
let put v i x ~hole:_ = set v i x

external push : 'a t -> 'a -> unit = "push" [@@mel.send]

(* The callers pop only when the array has an element. *)
external pop : 'a t -> 'a = "pop" [@@mel.send]
external unshift : 'a t -> 'a -> unit = "unshift" [@@mel.send]
external copy : 'a t -> 'a t = "slice" [@@mel.send]
external slice : 'a t -> int -> int -> 'a t = "slice" [@@mel.send]
external concat : 'a t -> 'a t -> 'a t = "concat" [@@mel.send]
external insert : 'a t -> int -> (_[@mel.as 0]) -> 'a -> unit = "splice" [@@mel.send]
external remove : 'a t -> int -> (_[@mel.as 1]) -> unit = "splice" [@@mel.send]
external reverse : 'a t -> unit = "reverse" [@@mel.send]
external sort : 'a t -> (('a -> 'a -> int)[@mel.uncurry]) -> unit = "sort" [@@mel.send]
external iter : 'a t -> (('a -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external iteri : 'a t -> (('a -> int -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external map : 'a t -> (('a -> 'b)[@mel.uncurry]) -> 'b t = "map" [@@mel.send]
external filter : 'a t -> (('a -> bool)[@mel.uncurry]) -> 'a t = "filter" [@@mel.send]
external find_index : 'a t -> (('a -> bool)[@mel.uncurry]) -> int = "findIndex" [@@mel.send]
external flat_map : 'a t -> (('a -> 'b t)[@mel.uncurry]) -> 'b t = "flatMap" [@@mel.send]
external flatten : 'a t t -> 'a t = "flat" [@@mel.send]
external index_of : string t -> string -> int = "indexOf" [@@mel.send]

let is_empty v = length v = 0
let last v = get v (length v - 1)

let find v test =
  let i = find_index v test in
  if i < 0 then None else Some (get v i)

let singleton x : 'a t = [| x |]
let of_array (a : 'a array) : 'a t = a

(* [range(start, limit, step)] of util.ts. *)
let range start limit step =
  let v = create () in
  let i = ref start in
  while if step < 0 then limit < !i else !i < limit do
    push v !i;
    i := !i + step
  done;
  v

let init n f = map (range 0 n 1) f

let rev_copy v =
  let v = copy v in
  reverse v;
  v
