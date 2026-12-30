(* element/zindex.ts: moves the selected elements through the z-order. *)

type direction = Left  (** towards the back *) | Right

let visible_from (elements : Element.t array) start step =
  let rec go position =
    if position < 0 || position >= Array.length elements then None
    else if elements.(position).is_deleted then go (position + step)
    else Some position
  in
  go start

(* The positions of the elements to move, and of deleted elements between two of them. *)
let positions_to_move elements to_move =
  let ids = Element.to_map to_move in
  let positions = Dynarray.create () and deleted = Dynarray.create () in
  let deleted_from = ref (-1) in
  Array.iteri
    (fun position (element : Element.t) ->
      if Ordered_map.mem ids element.id then begin
        Dynarray.append positions deleted;
        Dynarray.add_last positions position;
        Dynarray.clear deleted;
        deleted_from := position + 1
      end
      else if element.is_deleted && !deleted_from = position then begin
        Dynarray.add_last deleted position;
        deleted_from := position + 1
      end
      else Dynarray.clear deleted)
    elements;
  Dynarray.to_array positions

let elements_at elements positions = Element.to_map (Array.map (Array.get elements) positions)

(* The first and the last position of each run of neighbors. *)
let contiguous_runs positions =
  let runs = Dynarray.create () in
  Array.iter
    (fun position ->
      match Dynarray.find_last runs with
      | Some (first, last) when last = position - 1 ->
          Dynarray.set runs (Dynarray.length runs - 1) (first, position)
      | _ -> Dynarray.add_last runs (position, position))
    positions;
  Dynarray.to_list runs

(* The position that a run moves to: past the next visible element, or past its whole group. *)
let target_position (elements : Element.t array) boundary direction =
  let candidate =
    match direction with
    | Left -> visible_from elements (max 0 (boundary - 1)) (-1)
    | Right -> visible_from elements (boundary + 1) 1
  in
  let past_group position =
    match Arrays.last elements.(position).group_ids with
    | None -> Some position
    | Some group_id ->
        let siblings = Selection.elements_in_group group_id elements in
        let sibling = match direction with Left -> siblings.(0) | Right -> siblings.(Array.length siblings - 1) in
        Array.find_index (fun element -> element == sibling) elements
  in
  Option.bind candidate past_group

let move_by_one all ids direction =
  let positions = positions_to_move all (Selection.elements ids all) in
  let targets = elements_at all positions in
  let runs = contiguous_runs positions in
  let runs = match direction with Left -> runs | Right -> List.rev runs in
  let move elements (first, last) =
    let boundary = match direction with Left -> first | Right -> last in
    match target_position elements boundary direction with
    | None -> elements
    | Some target when target = boundary -> elements
    | Some target -> (
        let part = Arrays.slice elements in
        let moving = part first (last + 1) in
        match direction with
        | Left ->
            Array.concat [ part 0 target; moving; part target first; Arrays.from elements (last + 1) ]
        | Right ->
            Array.concat
              [ part 0 first; part (last + 1) (target + 1); moving; Arrays.from elements (target + 1) ])
  in
  let elements = List.fold_left move all runs in
  Order.sync_moved elements targets;
  elements

let move_to_end elements ids direction =
  let selected = Element.to_map (Selection.elements ids elements) in
  let to_move = Arrays.filter (fun (element : Element.t) -> Ordered_map.mem selected element.id) elements in
  let positions = positions_to_move elements to_move in
  let targets = elements_at elements positions in
  let first, last =
    match direction with
    | Left -> (0, Option.value (Arrays.last positions) ~default:(-1))
    | Right -> ((if Arrays.is_empty positions then 0 else positions.(0)), Array.length elements - 1)
  in
  let displaced = Dynarray.create () in
  for position = first to last do
    if not (Array.mem position positions) then Dynarray.add_last displaced elements.(position)
  done;
  let displaced = Dynarray.to_array displaced and moving = Ordered_map.values targets in
  let before = Arrays.slice elements 0 first and after = Arrays.from elements (last + 1) in
  let moved =
    match direction with
    | Left -> Array.concat [ before; moving; displaced; after ]
    | Right -> Array.concat [ before; displaced; moving; after ]
  in
  Order.sync_moved moved targets;
  moved
