(* element/selection.ts and element/groups.ts: which elements and groups are selected. *)

type ids = (string, unit) Hashtbl.t

type t = {
  element_ids : ids;
  group_ids : bool Ordered_map.t;  (** [false] when only one element of the group is left *)
}

let ids_of elements : ids =
  let ids = Hashtbl.create 16 in
  Array.iter (fun (element : Element.t) -> Hashtbl.replace ids element.id ()) elements;
  ids

let empty () = { element_ids = ids_of [||]; group_ids = Ordered_map.create () }

(* The selected ones of [elements], in their order. *)
let elements (ids : ids) elements =
  Arrays.filter (fun (element : Element.t) -> Hashtbl.mem ids element.id) elements

let elements_in_group group_id elements = Arrays.filter (Element.is_in_group group_id) elements

(* The elements that are completely in the box. *)
let in_box (box : Element.t) elements =
  let outer, _ = Element_bounds.coords box in
  let is_inside element =
    let inner = Element_bounds.get element in
    outer.min_x <= inner.min_x && outer.min_y <= inner.min_y && outer.max_x >= inner.max_x
    && outer.max_y >= inner.max_y
  in
  Arrays.filter is_inside elements

let merge (a : ids) (b : ids) : ids =
  let merged = Hashtbl.copy a in
  Hashtbl.replace_seq merged (Hashtbl.to_seq b);
  merged

let same_ids (a : ids) (b : ids) =
  Hashtbl.length a = Hashtbl.length b && Seq.for_all (Hashtbl.mem b) (Hashtbl.to_seq_keys a)

(* Selects these elements, and everything in the outermost groups that they are in. *)
let of_elements ids visible previous =
  let keep next = if same_ids previous.element_ids next then previous.element_ids else next in
  let group_ids = Ordered_map.create () in
  let selected = elements ids visible in
  if Arrays.is_empty selected then { element_ids = keep ids; group_ids }
  else begin
    Array.iter
      (fun (element : Element.t) ->
        Option.iter (fun group_id -> Ordered_map.set group_ids group_id true) (Arrays.last element.group_ids))
      selected;
    let in_groups = Hashtbl.create 16 in
    let members = Ordered_map.create () in
    let add_member (element : Element.t) =
      match Array.find_opt (Ordered_map.mem group_ids) element.group_ids with
      | None -> ()
      | Some group_id -> (
          Hashtbl.replace in_groups element.id ();
          match Ordered_map.find_opt members group_id with
          | Some ids -> Dynarray.add_last ids element.id
          | None -> Ordered_map.set members group_id (Dynarray.of_array [| element.id |]))
    in
    Array.iter add_member visible;
    (* One element is not a group. *)
    Ordered_map.iter
      (fun group_id ids -> if Dynarray.length ids < 2 then Ordered_map.set group_ids group_id false)
      members;
    { element_ids = keep (merge ids in_groups); group_ids }
  end

(* [selectGroup]: selects a whole group and nothing else as a group. *)
let with_group selection group_id visible =
  let members = ids_of (elements_in_group group_id visible) in
  let group_ids = Ordered_map.create () in
  if Hashtbl.length members < 2 then { selection with group_ids }
  else begin
    Ordered_map.set group_ids group_id true;
    { element_ids = merge selection.element_ids members; group_ids }
  end

let has_group selection group_id = Option.value (Ordered_map.find_opt selection.group_ids group_id) ~default:false

let selected_groups selection =
  let groups = Dynarray.create () in
  Ordered_map.iter
    (fun group_id is_selected -> if is_selected then Dynarray.add_last groups group_id)
    selection.group_ids;
  Dynarray.to_array groups
