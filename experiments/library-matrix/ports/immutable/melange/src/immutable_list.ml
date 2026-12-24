(* List.js of Immutable.js 5.2.1 for int values: a 32-way trie of fixed depth plus a tail node
   with the last one to 32 values. [origin] and [capacity] are the raw indices of the first value
   and of the end, so shifting and unshifting move the origin. *)

open Arrays

let shift_step = 5
let size = 32
let mask = 31
let max_list_size = 1073741824

(* [VNode]: nodes on inner levels, values on level 0. An array may be shorter than 32. *)
type vnode =
  | Nil  (** the [undefined] of a region without nodes *)
  | Branch of { owner : Owner.t; mutable children : vnode array }
  | Leaf of { owner : Owner.t; mutable values : int array }

type t =
  { mutable size : int
  ; mutable origin : int
  ; mutable capacity : int
  ; mutable level : int
  ; mutable root : vnode
  ; mutable tail : vnode
  ; mutable owner : Owner.t
  ; mutable altered : bool
  }

let make_list origin capacity level root tail owner =
  { size = capacity - origin; origin; capacity; level; root; tail; owner; altered = false }

let empty () = make_list 0 0 shift_step Nil Nil Owner.none

(* The value of a leaf slot outside the list's bounds, which nothing reads. *)
let hole = 0
let tail_offset size = if size < 32 then 0 else ((size - 1) lsr shift_step) lsl shift_step

let node_length = function
  | Nil -> 0
  | Branch { children; _ } -> Array.length children
  | Leaf { values; _ } -> Array.length values

let child_at node idx =
  match node with
  | Branch { children; _ } when idx < Array.length children -> Array.unsafe_get children idx
  | _ -> Nil

(* [editableVNode], followed by the write of one slot. *)
let set_child node owner idx child =
  match node with
  | Branch ({ owner = node_owner; children } as this) when Owner.is_owned owner node_owner ->
      this.children <- put children idx child ~hole:Nil;
      node
  | Branch { children; _ } -> Branch { owner; children = put_copy children idx child ~hole:Nil }
  | Nil | Leaf _ -> Branch { owner; children = put [||] idx child ~hole:Nil }

let set_value node owner idx value =
  match node with
  | Leaf ({ owner = node_owner; values } as this) when Owner.is_owned owner node_owner ->
      this.values <- put values idx value ~hole;
      node
  | Leaf { values; _ } -> Leaf { owner; values = put_copy values idx value ~hole }
  | Nil | Branch _ -> Leaf { owner; values = put [||] idx value ~hole }

let rec remove_before node owner level index =
  let length = node_length node in
  if index land ((1 lsl (level + shift_step)) - 1) = 0 || length = 0 then node
  else
    let origin_index = (index lsr level) land mask in
    match node with
    | Nil -> node
    | Leaf { owner = node_owner; values } ->
        if origin_index >= length then Leaf { owner; values = [||] }
        else if origin_index = 0 then node
        else begin
          let is_editable = Owner.is_owned owner node_owner in
          let values = if is_editable then values else copy values in
          Array.fill values 0 origin_index hole;
          if is_editable then node else Leaf { owner; values }
        end
    | Branch { owner = node_owner; children } ->
        if origin_index >= length then Branch { owner; children = [||] }
        else
          let old_child = Array.unsafe_get children origin_index in
          let new_child = remove_before old_child owner (level - shift_step) index in
          if origin_index = 0 && (new_child == Nil || new_child == old_child) then node
          else begin
            let is_editable = Owner.is_owned owner node_owner in
            let children = if is_editable then children else copy children in
            Array.fill children 0 origin_index Nil;
            Array.unsafe_set children origin_index new_child;
            if is_editable then node else Branch { owner; children }
          end

let rec remove_after node owner level index =
  let length = node_length node in
  if index = (if level > 0 then 1 lsl (level + shift_step) else size) || length = 0 then node
  else
    let size_index = ((index - 1) lsr level) land mask in
    if size_index >= length then node
    else
      match node with
      | Nil -> node
      | Leaf ({ owner = node_owner; values } as this) ->
          if Owner.is_owned owner node_owner then begin
            this.values <- truncate values (size_index + 1);
            node
          end
          else Leaf { owner; values = truncate (copy values) (size_index + 1) }
      | Branch ({ owner = node_owner; children } as this) ->
          let old_child = Array.unsafe_get children size_index in
          let new_child = remove_after old_child owner (level - shift_step) index in
          if new_child == old_child && size_index = length - 1 then node
          else begin
            let is_editable = Owner.is_owned owner node_owner in
            let children = if is_editable then children else copy children in
            let children = truncate children (size_index + 1) in
            Array.unsafe_set children size_index new_child;
            if is_editable then begin
              this.children <- children;
              node
            end
            else Branch { owner; children }
          end

(* The leaf that holds the raw index, or Nil for a region without one. *)
let list_node_for list raw_index =
  if raw_index >= tail_offset list.capacity then list.tail
  else if raw_index < 1 lsl (list.level + shift_step) then begin
    let node = ref list.root in
    let level = ref list.level in
    while !node != Nil && !level > 0 do
      node := child_at !node ((raw_index lsr !level) land mask);
      level := !level - shift_step
    done;
    !node
  end
  else Nil

(* Returns the node itself when it held the value already. *)
let rec update_vnode node owner level index value did_alter =
  let idx = (index lsr level) land mask in
  if level > 0 then
    let lower = child_at node idx in
    let new_lower = update_vnode lower owner (level - shift_step) index value did_alter in
    if new_lower == lower then node else set_child node owner idx new_lower
  else
    match node with
    | Leaf { values; _ }
      when idx < Array.length values && Int.equal (Array.unsafe_get values idx) value ->
        node
    | _ ->
        did_alter := true;
        set_value node owner idx value

(* Puts the old tail at its place in the trie. *)
let rec merge_tail node owner level tail_offset tail =
  let idx = (tail_offset lsr level) land mask in
  if level > shift_step then
    set_child node owner idx
      (merge_tail (child_at node idx) owner (level - shift_step) tail_offset tail)
  else set_child node owner idx tail

let clear list =
  if list.size = 0 then list
  else if list.owner != Owner.none then begin
    list.size <- 0;
    list.origin <- 0;
    list.capacity <- 0;
    list.level <- shift_step;
    list.root <- Nil;
    list.tail <- Nil;
    list.altered <- true;
    list
  end
  else empty ()

(* [validateListBoundsRequest]: keeps the origin and the capacity in the trie's 32-bit range. *)
let validate_bounds origin capacity =
  if capacity > max_list_size || origin < -max_list_size || capacity - origin > max_list_size then
    invalid_arg "Invalid List size: a List cannot hold more than 1073741824 (2 ** 30) values."

(* Moves the start by [start] and sets the end: relative to the old end when [stop] is negative,
   unchanged when it is None. *)
let set_list_bounds list start stop =
  let owner = if list.owner == Owner.none then Owner.make () else list.owner in
  let old_origin = ref list.origin in
  let old_capacity = ref list.capacity in
  let new_origin = ref (list.origin + start) in
  let new_capacity =
    ref
      (match stop with
      | None -> list.capacity
      | Some stop -> if stop < 0 then list.capacity + stop else list.origin + stop)
  in
  validate_bounds !new_origin !new_capacity;
  if !new_origin = !old_origin && !new_capacity = !old_capacity then list
  else if !new_origin >= !new_capacity then
    (* If it's going to end after it starts, it's empty. *)
    clear list
  else begin
    let new_level = ref list.level in
    let new_root = ref list.root in

    (* A new origin below zero needs a higher root, which shifts every raw index. *)
    let offset_shift = ref 0 in
    while !new_origin + !offset_shift < 0 do
      let children = if node_length !new_root > 0 then [| Nil; !new_root |] else [||] in
      new_root := Branch { owner; children };
      new_level := !new_level + shift_step;
      offset_shift := !offset_shift + (1 lsl !new_level)
    done;
    if !offset_shift <> 0 then begin
      new_origin := !new_origin + !offset_shift;
      old_origin := !old_origin + !offset_shift;
      new_capacity := !new_capacity + !offset_shift;
      old_capacity := !old_capacity + !offset_shift
    end;

    let old_tail_offset = tail_offset !old_capacity in
    let new_tail_offset = tail_offset !new_capacity in

    (* A new size might need a higher root. From 2 ** 31 on, a level holds every size. *)
    while
      !new_level + shift_step < 31 && new_tail_offset >= 1 lsl (!new_level + shift_step)
    do
      let children = if node_length !new_root > 0 then [| !new_root |] else [||] in
      new_root := Branch { owner; children };
      new_level := !new_level + shift_step
    done;

    (* Locate or create the new tail. *)
    let old_tail = list.tail in
    let new_tail =
      ref
        (if new_tail_offset < old_tail_offset then list_node_for list (!new_capacity - 1)
         else if new_tail_offset > old_tail_offset then Leaf { owner; values = [||] }
         else old_tail)
    in

    if new_tail_offset > old_tail_offset && !new_origin < !old_capacity && node_length old_tail > 0
    then new_root := merge_tail !new_root owner !new_level old_tail_offset old_tail;

    (* If the size has been reduced, the tail may need a trim. *)
    if !new_capacity < !old_capacity then new_tail := remove_after !new_tail owner 0 !new_capacity;

    if !new_origin >= new_tail_offset then begin
      (* The new origin is within the tail: no root is needed. *)
      new_origin := !new_origin - new_tail_offset;
      new_capacity := !new_capacity - new_tail_offset;
      new_level := shift_step;
      new_root := Nil;
      new_tail := remove_before !new_tail owner 0 !new_origin
    end
    else if !new_origin > !old_origin || new_tail_offset < old_tail_offset then begin
      (* The root has been trimmed: find the top node of what is left. *)
      offset_shift := 0;
      let searching = ref true in
      while !searching && !new_root != Nil do
        let begin_index = (!new_origin lsr !new_level) land mask in
        if begin_index <> new_tail_offset lsr !new_level then searching := false
        else begin
          offset_shift := !offset_shift + ((1 lsl !new_level) * begin_index);
          new_level := !new_level - shift_step;
          new_root := child_at !new_root begin_index
        end
      done;

      (* Trim the new sides of the new root. *)
      if !new_origin > !old_origin then
        new_root := remove_before !new_root owner !new_level (!new_origin - !offset_shift);
      if new_tail_offset < old_tail_offset then
        new_root := remove_after !new_root owner !new_level (new_tail_offset - !offset_shift);
      if !offset_shift <> 0 then begin
        new_origin := !new_origin - !offset_shift;
        new_capacity := !new_capacity - !offset_shift
      end
    end;

    if list.owner != Owner.none then begin
      list.size <- !new_capacity - !new_origin;
      list.origin <- !new_origin;
      list.capacity <- !new_capacity;
      list.level <- !new_level;
      list.root <- !new_root;
      list.tail <- !new_tail;
      list.altered <- true;
      list
    end
    else make_list !new_origin !new_capacity !new_level !new_root !new_tail Owner.none
  end

let ensure_owner list owner =
  if owner == list.owner then list
  else if owner != Owner.none then
    make_list list.origin list.capacity list.level list.root list.tail owner
  else if list.size = 0 then empty ()
  else begin
    list.owner <- Owner.none;
    list.altered <- false;
    list
  end

let with_mutations list fn =
  let draft = if list.owner == Owner.none then ensure_owner list (Owner.make ()) else list in
  fn draft;
  if draft.altered then ensure_owner draft list.owner else list

(* [wrapIndex]: a negative index counts from the end. *)
let wrap_index list index = if index < 0 then list.size + index else index

let get list index not_set =
  let index = wrap_index list index in
  if index >= 0 && index < list.size then
    let index = index + list.origin in
    match list_node_for list index with
    | Leaf { values; _ } -> Array.unsafe_get values (index land mask)
    | Nil | Branch _ -> not_set
  else not_set

let rec set list index value =
  let index = wrap_index list index in
  if index >= list.size || index < 0 then
    with_mutations list (fun list ->
        ignore
          (if index < 0 then set (set_list_bounds list index None) 0 value
           else set (set_list_bounds list 0 (Some (index + 1))) index value))
  else begin
    let index = index + list.origin in
    let did_alter = ref false in
    let in_tail = index >= tail_offset list.capacity in
    let new_tail =
      if in_tail then update_vnode list.tail list.owner 0 index value did_alter else list.tail
    in
    let new_root =
      if in_tail then list.root
      else update_vnode list.root list.owner list.level index value did_alter
    in
    if not !did_alter then list
    else if list.owner != Owner.none then begin
      list.root <- new_root;
      list.tail <- new_tail;
      list.altered <- true;
      list
    end
    else make_list list.origin list.capacity list.level new_root new_tail Owner.none
  end

let push list value =
  let old_size = list.size in
  with_mutations list (fun list ->
      ignore (set_list_bounds list 0 (Some (old_size + 1)));
      ignore (set list old_size value))

let pop list = set_list_bounds list 0 (Some (-1))

let unshift list value =
  with_mutations list (fun list ->
      ignore (set_list_bounds list (-1) None);
      ignore (set list 0 value))

let shift list = set_list_bounds list 1 None

let resolve_index index size =
  if index < 0 then Int.max 0 (size + index) else Int.min size index

let slice list start stop =
  let size = list.size in
  if (start = 0 || start <= -size) && stop >= size then list
  else set_list_bounds list (resolve_index start size) (Some (resolve_index stop size))

(* [iterateList]: a function that returns the next value, and None at the end. *)
let iterate_list list =
  let left = list.origin in
  let right = list.capacity in
  let tail_pos = tail_offset right in
  let rec iterate_node_or_leaf node level offset =
    if level = 0 then iterate_leaf node offset else iterate_node node level offset
  and iterate_leaf node offset =
    let node = if offset = tail_pos then list.tail else node in
    let values = match node with Leaf { values; _ } -> values | Nil | Branch _ -> [||] in
    let from = ref (if offset > left then 0 else left - offset) in
    let stop = Int.min (right - offset) size in
    fun () ->
      if !from = stop then None
      else begin
        let idx = !from in
        from := idx + 1;
        Some (Array.unsafe_get values idx)
      end
  and iterate_node node level offset =
    let values = ref (fun () -> None) in
    let from = ref (if offset > left then 0 else (left - offset) asr level) in
    let stop = Int.min (((right - offset) asr level) + 1) size in
    let rec next () =
      match !values () with
      | Some _ as value -> value
      | None ->
          if !from = stop then None
          else begin
            let idx = !from in
            from := idx + 1;
            values :=
              iterate_node_or_leaf (child_at node idx) (level - shift_step)
                (offset + (idx lsl level));
            next ()
          end
    in
    next
  in
  iterate_node_or_leaf list.root list.level 0

let iter list fn =
  let next = iterate_list list in
  let rec go () =
    match next () with
    | Some value ->
        fn value;
        go ()
    | None -> ()
  in
  go ()
