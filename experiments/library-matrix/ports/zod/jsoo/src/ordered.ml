(* Hash tables that remember the order of insertion, as JavaScript's [Map] and [Set] do. *)

module type S = sig
  type key
  type 'a t

  val create : unit -> 'a t
  val length : 'a t -> int
  val mem : 'a t -> key -> bool
  val find_opt : 'a t -> key -> 'a option
  val replace : 'a t -> key -> 'a -> unit
  val iter : (key -> 'a -> unit) -> 'a t -> unit
  val to_list : 'a t -> (key * 'a) list
  val of_list : (key * 'a) list -> 'a t
end

module Make (Key : Hashtbl.HashedType) : S with type key = Key.t = struct
  module Table = Hashtbl.Make (Key)

  type key = Key.t
  type 'a t = { index : int Table.t; entries : (key * 'a) Dynarray.t }

  let create () = { index = Table.create 8; entries = Dynarray.create () }
  let length map = Dynarray.length map.entries
  let mem map key = Table.mem map.index key

  let find_opt map key =
    match Table.find_opt map.index key with
    | Some index -> Some (snd (Dynarray.get map.entries index))
    | None -> None

  let replace map key value =
    match Table.find_opt map.index key with
    | Some index -> Dynarray.set map.entries index (key, value)
    | None ->
        Table.add map.index key (length map);
        Dynarray.add_last map.entries (key, value)

  let iter visit map = Dynarray.iter (fun (key, value) -> visit key value) map.entries
  let to_list map = Dynarray.to_list map.entries

  let of_list entries =
    let map = create () in
    List.iter (fun (key, value) -> replace map key value) entries;
    map
end
