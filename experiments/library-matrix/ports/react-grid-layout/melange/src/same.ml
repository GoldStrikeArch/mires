(* react/utils: comparing layouts. *)
open Model

let is_same_number (a : float) b = a = b || (Float.is_nan a && Float.is_nan b)
let pairwise is_same a b = a == b || (Array.length a = Array.length b && Array.for_all2 is_same a b)

let is_same_option is_same a b =
  match (a, b) with Some a, Some b -> is_same a b | None, None -> true | Some _, None | None, Some _ -> false

let is_same_item ?(ignore_moved = false) (a : layout_item) (b : layout_item) =
  let is_same_limit = is_same_option (fun (a : float) b -> a = b) in
  let is_same_flag = is_same_option Bool.equal in
  a == b
  || String.equal a.i b.i && is_same_number a.x b.x && is_same_number a.y b.y && is_same_number a.w b.w
     && is_same_number a.h b.h && is_same_limit a.min_w b.min_w && is_same_limit a.max_w b.max_w
     && is_same_limit a.min_h b.min_h && is_same_limit a.max_h b.max_h
     && (ignore_moved || a.moved = b.moved)
     && a.static = b.static
     && is_same_flag a.is_draggable b.is_draggable
     && is_same_flag a.is_resizable b.is_resizable
     && is_same_option (pairwise ( = )) a.resize_handles b.resize_handles
     && is_same_option ( == ) a.constraints b.constraints
     && is_same_flag a.is_bounded b.is_bounded

let is_equal (a : layout) b = pairwise is_same_item a b
let is_same_layout (a : layout) b = pairwise (is_same_item ~ignore_moved:true) a b

let is_same_positions (a : layout) b =
  pairwise
    (fun (a : layout_item) (b : layout_item) ->
      String.equal a.i b.i && a.x = b.x && a.y = b.y && a.w = b.w && a.h = b.h && a.moved = b.moved
      && a.static = b.static)
    a b

let index_by_id (layout : layout) =
  let map = Table.Names.create 64 in
  Array.iter (fun (item : layout_item) -> if not (Table.Names.mem map item.i) then Table.Names.replace map item.i item) layout;
  map
