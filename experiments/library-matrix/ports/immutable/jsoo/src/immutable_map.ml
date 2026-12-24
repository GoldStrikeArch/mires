(* Map.js of Immutable.js 5.2.1 for int values: a persistent hash trie, 32 ways per level. An
   update copies the path to the changed leaf, except for nodes that the map's own
   [with_mutations] session created: those carry its owner and change in place. *)

open Arrays

let shift_step = 5
let size = 32
let mask = 31
let max_array_map_size = 8
let max_bitmap_indexed_size = 16
let min_hash_array_map_size = 8
let min_hash_collision_index_size = 16

(* The [undefined] key hash of the original. [Keys.smi] never returns it. *)
let unhashed = min_int

let pop_count x =
  let x = x - ((x asr 1) land 0x55555555) in
  let x = (x land 0x33333333) + ((x asr 2) land 0x33333333) in
  let x = (x + (x asr 4)) land 0x0f0f0f0f in
  let x = x + (x asr 8) in
  let x = x + (x asr 16) in
  x land 0x7f

let set_at nodes idx node can_edit =
  let nodes = if can_edit then nodes else copy nodes in
  Array.unsafe_set nodes idx node;
  nodes

let splice_in nodes idx node can_edit =
  let length = Array.length nodes in
  if can_edit && idx = length then put nodes idx node ~hole:node
  else begin
    let longer = Array.make (length + 1) node in
    for i = 0 to idx - 1 do
      Array.unsafe_set longer i (Array.unsafe_get nodes i)
    done;
    for i = idx to length - 1 do
      Array.unsafe_set longer (i + 1) (Array.unsafe_get nodes i)
    done;
    longer
  end

let splice_out nodes idx can_edit =
  let length = Array.length nodes - 1 in
  if can_edit && idx = length then drop_last nodes
  else begin
    let shorter = Array.sub nodes 0 length in
    for i = idx to length - 1 do
      Array.unsafe_set shorter i (Array.unsafe_get nodes (i + 1))
    done;
    shorter
  end

(* The removal of ArrayMapNode and HashCollisionNode: the last entry fills the gap. *)
let swap_pop entries idx =
  let last = Vec.length entries - 1 in
  if idx <> last then Vec.set entries idx (Vec.get entries last);
  Vec.drop_last entries

module Index = Hashtbl.Make (struct
  type t = int

  let equal = Int.equal
  let hash hash = hash land max_int
end)

module Make (Key : Keys.S) = struct
  type entry = { key : Key.t; mutable value : int }

  type node =
    | Nil  (** the [undefined] of an empty slot and of a removed node *)
    | Array_map of { owner : Owner.t; entries : entry Vec.t }
    | Bitmap_indexed of { owner : Owner.t; mutable bitmap : int; mutable nodes : node array }
    | Hash_array_map of { owner : Owner.t; mutable count : int; nodes : node array }
    | Hash_collision of
        { owner : Owner.t
        ; key_hash : int
        ; entries : entry Vec.t
        ; (* Entry positions by secondary hash, built on demand for a large node. *)
          mutable index : int Vec.t Index.t option
        }
    | Value of { owner : Owner.t; key_hash : int; entry : entry }

  type t =
    { mutable size : int; mutable root : node; mutable owner : Owner.t; mutable altered : bool }

  let fragment key_hash shift = (key_hash lsr shift) land mask
  let hash_of key_hash key = if key_hash = unhashed then (Key.hash key [@u]) else key_hash

  (* The position of [key], or the length of [entries]. *)
  let scan entries key =
    let length = Vec.length entries in
    let idx = ref 0 in
    while !idx < length && not (Key.equal key (Vec.get entries !idx).key [@u]) do
      incr idx
    done;
    !idx

  let add_position index key position =
    let secondary = (Key.hash_collision key [@u]) in
    match Index.find_opt index secondary with
    | Some positions -> Vec.push positions position
    | None -> Index.add index secondary (Vec.of_array [| position |])

  let build_index entries =
    let index = Index.create (Vec.length entries) in
    for position = 0 to Vec.length entries - 1 do
      add_position index (Vec.get entries position).key position
    done;
    index

  let look_up index entries key =
    match Index.find_opt index (Key.hash_collision key [@u]) with
    | None -> Vec.length entries
    | Some positions ->
        let rec search i =
          if i >= Vec.length positions then Vec.length entries
          else
            let position = Vec.get positions i in
            if (Key.equal key (Vec.get entries position).key [@u]) then position else search (i + 1)
        in
        search 0

  let value_at entries idx =
    if idx < Vec.length entries then Some (Vec.get entries idx).value else None

  let rec find node shift key_hash key =
    match node with
    | Nil -> None
    | Array_map { entries; _ } -> value_at entries (scan entries key)
    | Bitmap_indexed { bitmap; nodes; _ } ->
        let key_hash = hash_of key_hash key in
        let bit = 1 lsl fragment key_hash shift in
        if bitmap land bit = 0 then None
        else
          find
            (Array.unsafe_get nodes (pop_count (bitmap land (bit - 1))))
            (shift + shift_step) key_hash key
    | Hash_array_map { nodes; _ } ->
        let key_hash = hash_of key_hash key in
        find (Array.unsafe_get nodes (fragment key_hash shift)) (shift + shift_step) key_hash key
    | Hash_collision ({ entries; _ } as this) -> (
        (match this.index with
        | None when Vec.length entries >= min_hash_collision_index_size ->
            this.index <- Some (build_index entries)
        | _ -> ());
        match this.index with
        | Some index -> value_at entries (look_up index entries key)
        | None -> value_at entries (scan entries key))
    | Value { entry; _ } -> if (Key.equal key entry.key [@u]) then Some entry.value else None

  let is_leaf = function Value _ | Hash_collision _ -> true | _ -> false

  let pack_nodes owner nodes count excluding =
    let bitmap = ref 0 in
    let packed = Array.make count Nil in
    let next = ref 0 in
    for i = 0 to Array.length nodes - 1 do
      match Array.unsafe_get nodes i with
      | Nil -> ()
      | node ->
          if i <> excluding then begin
            bitmap := !bitmap lor (1 lsl i);
            Array.unsafe_set packed !next node;
            incr next
          end
    done;
    Bitmap_indexed { owner; bitmap = !bitmap; nodes = packed }

  let expand_nodes owner nodes bitmap including node =
    let expanded = Array.make size Nil in
    let count = ref 0 in
    let bits = ref bitmap in
    let i = ref 0 in
    while !bits <> 0 do
      if !bits land 1 <> 0 then begin
        Array.unsafe_set expanded !i (Array.unsafe_get nodes !count);
        incr count
      end;
      incr i;
      bits := !bits lsr 1
    done;
    Array.unsafe_set expanded including node;
    Hash_array_map { owner; count = !count + 1; nodes = expanded }

  (* [mergeIntoNode] for a leaf [node] with the hash [node_hash]. Only a value node can meet its
     own hash here. *)
  let rec merge_into_node node node_hash owner shift key_hash entry =
    match node with
    | Value { entry = first; _ } when node_hash = key_hash ->
        Hash_collision { owner; key_hash; entries = Vec.of_array [| first; entry |]; index = None }
    | _ ->
        let idx1 = fragment node_hash shift in
        let idx2 = fragment key_hash shift in
        let nodes =
          if idx1 = idx2 then
            [| merge_into_node node node_hash owner (shift + shift_step) key_hash entry |]
          else
            let added = Value { owner; key_hash; entry } in
            if idx1 < idx2 then [| node; added |] else [| added; node |]
        in
        Bitmap_indexed { owner; bitmap = (1 lsl idx1) lor (1 lsl idx2); nodes }

  (* Whether setting the current value [current], if any, to [value] changes nothing. *)
  let unchanged exists current value =
    match value with Some value -> exists && Int.equal current value | None -> not exists

  (* Sets [key] to [value], or removes it when [value] is None. The result is the same node when
     nothing changed, and Nil when nothing is left. *)
  let rec update node owner shift key_hash key value did_change_size did_alter =
    match node with
    | Nil -> (
        match value with
        | None -> node
        | Some value ->
            did_alter := true;
            did_change_size := true;
            Value { owner; key_hash; entry = { key; value } })
    | Array_map { owner = node_owner; entries } -> (
        let length = Vec.length entries in
        let idx = scan entries key in
        let exists = idx < length in
        if unchanged exists (if exists then (Vec.get entries idx).value else 0) value then node
        else begin
          did_alter := true;
          if Option.is_none value || not exists then did_change_size := true;
          match value with
          | None when length = 1 -> Nil
          | Some value when (not exists) && length >= max_array_map_size ->
              create_nodes owner entries key value
          | _ ->
              let is_editable = Owner.is_owned owner node_owner in
              let entries = if is_editable then entries else Vec.copy entries in
              (match value with
              | None -> swap_pop entries idx
              | Some value ->
                  if exists then Vec.set entries idx { key; value }
                  else Vec.push entries { key; value });
              if is_editable then node else Array_map { owner; entries }
        end)
    | Bitmap_indexed ({ owner = node_owner; bitmap; nodes } as this) ->
        let key_hash = hash_of key_hash key in
        let frag = fragment key_hash shift in
        let bit = 1 lsl frag in
        let exists = bitmap land bit <> 0 in
        if (not exists) && Option.is_none value then node
        else begin
          let idx = pop_count (bitmap land (bit - 1)) in
          let child = if exists then Array.unsafe_get nodes idx else Nil in
          let new_child =
            update child owner (shift + shift_step) key_hash key value did_change_size did_alter
          in
          if new_child == child then node
          else begin
            let length = Array.length nodes in
            let removed = new_child == Nil in
            if (not exists) && length >= max_bitmap_indexed_size then
              expand_nodes owner nodes bitmap frag new_child
            else if exists && removed && length = 2 && is_leaf (Array.unsafe_get nodes (idx lxor 1))
            then Array.unsafe_get nodes (idx lxor 1)
            else if exists && (not removed) && length = 1 && is_leaf new_child then new_child
            else begin
              let is_editable = Owner.is_owned owner node_owner in
              let new_bitmap =
                if not exists then bitmap lor bit
                else if removed then bitmap lxor bit
                else bitmap
              in
              let new_nodes =
                if not exists then splice_in nodes idx new_child is_editable
                else if removed then splice_out nodes idx is_editable
                else set_at nodes idx new_child is_editable
              in
              if is_editable then begin
                this.bitmap <- new_bitmap;
                this.nodes <- new_nodes;
                node
              end
              else Bitmap_indexed { owner; bitmap = new_bitmap; nodes = new_nodes }
            end
          end
        end
    | Hash_array_map ({ owner = node_owner; count; nodes } as this) ->
        let key_hash = hash_of key_hash key in
        let idx = fragment key_hash shift in
        let child = Array.unsafe_get nodes idx in
        if Option.is_none value && child == Nil then node
        else begin
          let new_child =
            update child owner (shift + shift_step) key_hash key value did_change_size did_alter
          in
          if new_child == child then node
          else begin
            let new_count =
              if child == Nil then count + 1 else if new_child == Nil then count - 1 else count
            in
            if new_count < count && new_count < min_hash_array_map_size then
              pack_nodes owner nodes new_count idx
            else begin
              let is_editable = Owner.is_owned owner node_owner in
              let new_nodes = set_at nodes idx new_child is_editable in
              if is_editable then begin
                this.count <- new_count;
                node
              end
              else Hash_array_map { owner; count = new_count; nodes = new_nodes }
            end
          end
        end
    | Hash_collision ({ owner = node_owner; key_hash = node_hash; entries; _ } as this) -> (
        let key_hash = hash_of key_hash key in
        if key_hash <> node_hash then
          match value with
          | None -> node
          | Some value ->
              did_alter := true;
              did_change_size := true;
              merge_into_node node node_hash owner shift key_hash { key; value }
        else begin
          let length = Vec.length entries in
          let is_editable = Owner.is_owned owner node_owner in
          (* Only a node that stays pays for an index: a persistent update copies the entries
             anyway. *)
          (match this.index with
          | None when is_editable && length >= min_hash_collision_index_size ->
              this.index <- Some (build_index entries)
          | _ -> ());
          let idx =
            match this.index with
            | Some index -> look_up index entries key
            | None -> scan entries key
          in
          let exists = idx < length in
          if unchanged exists (if exists then (Vec.get entries idx).value else 0) value then node
          else begin
            did_alter := true;
            if Option.is_none value || not exists then did_change_size := true;
            if Option.is_none value && length = 2 then
              Value { owner; key_hash; entry = Vec.get entries (idx lxor 1) }
            else begin
              let new_entries = if is_editable then entries else Vec.copy entries in
              (match value with
              | None ->
                  swap_pop new_entries idx;
                  (* The removal moved an entry: drop the stale index. *)
                  if is_editable then this.index <- None
              | Some value when exists -> Vec.set new_entries idx { key; value }
              | Some value -> (
                  Vec.push new_entries { key; value };
                  match this.index with
                  | Some index when is_editable -> add_position index key length
                  | _ -> ()));
              if is_editable then node
              else Hash_collision { owner; key_hash; entries = new_entries; index = None }
            end
          end
        end)
    | Value { owner = node_owner; key_hash = node_hash; entry } -> (
        let key_match = (Key.equal key entry.key [@u]) in
        if unchanged key_match entry.value value then node
        else begin
          did_alter := true;
          match value with
          | None ->
              did_change_size := true;
              Nil
          | Some value when key_match ->
              if Owner.is_owned owner node_owner then begin
                entry.value <- value;
                node
              end
              else Value { owner; key_hash = node_hash; entry = { key; value } }
          | Some value ->
              did_change_size := true;
              merge_into_node node node_hash owner shift (Key.hash key [@u]) { key; value }
        end)

  (* Replaces a full array map by a trie, built in place under one owner. *)
  and create_nodes owner entries key value =
    let owner = if owner == Owner.none then Owner.make () else owner in
    let node = ref (Value { owner; key_hash = (Key.hash key [@u]); entry = { key; value } }) in
    let ignored = ref false in
    for i = 0 to Vec.length entries - 1 do
      let entry = Vec.get entries i in
      node := update !node owner 0 unhashed entry.key (Some entry.value) ignored ignored
    done;
    !node

  let rec iterate node fn =
    match node with
    | Nil -> ()
    | Array_map { entries; _ } | Hash_collision { entries; _ } ->
        for i = 0 to Vec.length entries - 1 do
          fn (Vec.get entries i)
        done
    | Bitmap_indexed { nodes; _ } | Hash_array_map { nodes; _ } ->
        for i = 0 to Array.length nodes - 1 do
          iterate (Array.unsafe_get nodes i) fn
        done
    | Value { entry; _ } -> fn entry

  let make_map size root owner = { size; root; owner; altered = false }
  let empty = make_map 0 Nil Owner.none

  let commit map size root =
    if map.owner != Owner.none then begin
      map.size <- size;
      map.root <- root;
      map.altered <- true;
      map
    end
    else if root == Nil then empty
    else make_map size root Owner.none

  let update_map map key value =
    match (map.root, value) with
    | Nil, None -> map
    | Nil, Some value ->
        commit map 1 (Array_map { owner = map.owner; entries = Vec.of_array [| { key; value } |] })
    | root, _ ->
        let did_change_size = ref false in
        let did_alter = ref false in
        let new_root = update root map.owner 0 unhashed key value did_change_size did_alter in
        if not !did_alter then map
        else
          let change = if not !did_change_size then 0 else if Option.is_none value then -1 else 1 in
          commit map (map.size + change) new_root

  let look_up_key map key = find map.root 0 unhashed key

  let get map key not_set = match look_up_key map key with Some value -> value | None -> not_set
  let has map key = match look_up_key map key with Some _ -> true | None -> false
  let set map key value = update_map map key (Some value)
  let remove map key = update_map map key None

  let update map key not_set updater =
    let value = get map key not_set in
    let updated = updater value in
    if Int.equal updated value then map else set map key updated

  let ensure_owner map owner =
    if owner == map.owner then map
    else if owner != Owner.none then make_map map.size map.root owner
    else if map.size = 0 then empty
    else begin
      map.owner <- Owner.none;
      map.altered <- false;
      map
    end

  let with_mutations map fn =
    let draft = if map.owner == Owner.none then ensure_owner map (Owner.make ()) else map in
    fn draft;
    if draft.altered then ensure_owner draft map.owner else map

  let iter map fn = iterate map.root (fun entry -> fn entry.key entry.value)
end
