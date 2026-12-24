(* The hash map of the port: a JS [Map], which iterates in insertion order. No value is
   [undefined], so an absent one reads as [None]. *)

type ('k, 'v) t

external create : unit -> ('k, 'v) t = "Map" [@@mel.new]
external size : ('k, 'v) t -> int = "size" [@@mel.get]
external find : ('k, 'v) t -> 'k -> 'v option = "get" [@@mel.send]
external mem : ('k, 'v) t -> 'k -> bool = "has" [@@mel.send]
external set : ('k, 'v) t -> 'k -> 'v -> unit = "set" [@@mel.send]
external remove : ('k, 'v) t -> 'k -> unit = "delete" [@@mel.send]
external iter : ('k, 'v) t -> (('v -> 'k -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external entries : ('k, 'v) t -> ('k * 'v) Js.iterator = "entries" [@@mel.send]
external keys : ('k, 'v) t -> 'k Js.iterator = "keys" [@@mel.send]
external array_of : 'a Js.iterator -> 'a Vec.t = "from" [@@mel.scope "Array"]
external present : 'v option -> 'v = "%identity"

(* lib0's [map.setIfUndefined] *)
let find_or_add table key (create : (unit -> 'v)[@u]) =
  let value = find table key in
  if value == None then begin
    let value = create () [@u] in
    set table key value;
    value
  end
  else present value

type 'a step = { value : 'a option }

external next : 'a Js.iterator -> 'a step = "next" [@@mel.send]

(* The first entry that satisfies [f], in insertion order. *)
let find_entry table (f : ('k -> 'v -> bool)[@u]) =
  let entries = entries table in
  let rec go () =
    match (next entries).value with
    | Some (key, value) as entry -> if (f key value [@u]) then entry else go ()
    | None -> None
  in
  go ()

(* Entries sorted by descending client id. *)
let by_client table =
  let entries = array_of (entries table) in
  Vec.sort entries (fun [@u] (a, _) (b, _) -> b - a);
  entries
