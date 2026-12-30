(* What the user does. Each command edits the transform, or leaves it alone when it does not apply. *)

open Model

(* The random choices of one edit. *)
type choice = { from : int; upto : int; span : float; far : float; pick : int }

type t = Generator.t -> Transform.t -> choice -> unit

let size doc = (content doc).size
let has_type (generator : Generator.t) node name = node.node_type == Generator.node_type generator name

(* Never splits a surrogate pair, like the selections an editor gets from the browser. *)
let settle doc pos =
  let at = Resolved_pos.resolve doc pos in
  let offset = Resolved_pos.text_offset at in
  match Resolved_pos.child_at at (Resolved_pos.parent_index at) with
  | Some { body = Text text; _ } when offset > 0 && Text.is_low_surrogate (Text.unit_at text offset) -> pos - 1
  | _ -> pos

let after doc from distance = settle doc (min (size doc) (from + int_of_float distance))
let anywhere doc at = settle doc (int_of_float (at *. float_of_int (size doc + 1)))

(* A text selection starts and ends in textblocks. *)
let copy ?include_parents doc from upto =
  let in_textblock pos = (Resolved_pos.parent (Resolved_pos.resolve doc pos)).node_type.inline_content in
  if in_textblock from && in_textblock upto then Slice.of_range doc from upto ?include_parents else Slice.empty

let type_text generator (tr : Transform.t) { from; upto; pick; _ } =
  let at = Resolved_pos.resolve tr.doc from in
  let ty = (Resolved_pos.parent at).node_type in
  let text = Generator.write generator (1 + (pick mod 20)) ~lines:ty.spec.code in
  if ty.inline_content then
    let node = Generator.text generator text ~marks:(Resolved_pos.marks at) in
    Transform.replace_with tr from (if pick mod 4 <> 0 then from else upto) node
  else Transform.insert tr from (Generator.node generator "paragraph" [| Generator.text generator text |])

let backspace _ tr { from; upto; _ } = Transform.delete tr from upto

let delete_range _ (tr : Transform.t) { from; upto; far; _ } =
  Replace_range.delete_range tr from (after tr.doc upto (far *. far *. 120.))

let toggle_mark generator (tr : Transform.t) { from; upto; pick; _ } =
  let toggle mark =
    if not (Node.range_has_mark tr.doc ~from ~upto mark.mark_type) then Mark_range.add tr from upto mark
    else if pick land 64 <> 0 then Mark_range.remove tr from upto (fun other -> other.mark_type == mark.mark_type)
    else Mark_range.remove tr from upto (Mark.equal mark)
  in
  match pick mod 6 with
  | 0 -> toggle (Generator.link generator pick)
  | 1 -> toggle (Generator.comment generator pick)
  | 2 -> toggle (Generator.mark generator "em")
  | 3 -> toggle (Generator.mark generator "strong")
  | 4 -> toggle (Generator.mark generator "code")
  | _ -> Mark_range.remove tr from upto (fun _ -> true)

let split generator (tr : Transform.t) { from; pick; _ } =
  let at = Resolved_pos.resolve tr.doc from in
  let parent = Resolved_pos.parent at in
  let levels = 1 + (pick mod 2) in
  let types_after =
    if at.parent_offset = size parent && has_type generator parent "heading" then
      let paragraph = Some (Structure.specifier (Generator.node_type generator "paragraph")) in
      if levels = 1 then [| paragraph |] else [| None; paragraph |]
    else [||]
  in
  if Structure.can_split tr.doc from ~levels ~types_after then Structure.split tr from ~levels ~types_after

let join _ (tr : Transform.t) { from; pick; _ } =
  if pick mod 3 <> 0 then
    let direction = if pick land 8 <> 0 then Structure.After else Before in
    Option.iter (Structure.join tr) (Structure.join_point tr.doc from direction)
  else
    let at = Resolved_pos.resolve tr.doc from in
    let depth = Resolved_pos.depth at in
    if depth > 0 then
      let start = Resolved_pos.before at depth in
      if Structure.can_join tr.doc start then Structure.join tr start

let block_range ?accept (tr : Transform.t) from upto =
  let at = Resolved_pos.resolve tr.doc in
  Node_range.around (at from) (at upto) ?accept

let wrap generator tr { from; upto; pick; _ } =
  let find range =
    let find ?attrs name = Structure.find_wrapping range (Generator.node_type generator name) ?attrs in
    let wrapping =
      match pick mod 3 with
      | 0 -> find "blockquote"
      | 1 -> find "bullet_list"
      | _ -> find "ordered_list" ~attrs:(Generator.order (1 + (pick mod 9)))
    in
    Option.iter (Structure.wrap tr range) wrapping
  in
  Option.iter find (block_range tr from upto)

let lift generator tr { from; upto; pick; _ } =
  let is_list node =
    match Fragment.first_child (content node) with
    | Some child -> has_type generator child "list_item"
    | None -> false
  in
  let lift range = Option.iter (Structure.lift tr range) (Structure.lift_target range) in
  Option.iter lift (block_range tr from upto ?accept:(if pick mod 4 = 0 then Some is_list else None))

let set_block_type generator tr { from; upto; pick; _ } =
  let set ?attrs name = Structure.set_block_type tr from upto (Generator.node_type generator name) ?attrs in
  match pick mod 3 with
  | 0 -> set "paragraph"
  | 1 -> set "heading" ~attrs:(Generator.level (1 + (pick mod 4)))
  | _ -> set "code_block"

let paste _ (tr : Transform.t) { from; upto; span; far; pick } =
  let start = anywhere tr.doc far in
  let slice = copy tr.doc start (after tr.doc start (span *. 160.)) ~include_parents:(pick mod 8 = 0) in
  if Slice.size slice > 0 then
    if pick land 16 <> 0 then Transform.replace tr from upto ~slice else Replace_range.replace_range tr from upto slice

let insert_node generator tr { from; upto; pick; _ } =
  let node =
    match pick mod 4 with
    | 0 -> Node_type.create (Generator.node_type generator "horizontal_rule")
    | 1 -> Generator.image generator
    | 2 -> Option.get (Node_type.create_and_fill (Generator.node_type generator "table"))
    | _ ->
        let text = Generator.text generator (Generator.write generator 5) in
        Generator.node generator "heading" ~attrs:(Generator.level 2) [| text |]
  in
  Replace_range.replace_range_with tr from (if pick land 16 <> 0 then upto else from) node

let set_attrs generator (tr : Transform.t) { from; pick; _ } =
  let at = Resolved_pos.resolve tr.doc from in
  let value = 1 + (pick mod 9) in
  let set_type ?attrs depth name =
    Structure.set_node_markup tr (Resolved_pos.before at depth) (Generator.node_type generator name) ?attrs
  in
  let update depth attr other_type =
    if pick land 16 <> 0 then
      Transform.set_node_attribute tr (Resolved_pos.before at depth) attr (Json.Number value)
    else set_type depth other_type
  in
  let rec search depth =
    if depth > 0 then
      let node = Resolved_pos.node at depth in
      if has_type generator node "heading" then update depth "level" "paragraph"
      else if has_type generator node "ordered_list" then update depth "order" "bullet_list"
      else search (depth - 1)
    else if Resolved_pos.depth at > 0 && pick land 32 <> 0 then
      set_type (Resolved_pos.depth at) "heading" ~attrs:(Generator.level value)
    else
      Transform.set_doc_attribute tr "version"
        (if pick land 64 <> 0 then Number value else Json.string (Printf.sprintf "x%d" value))
  in
  search (Resolved_pos.depth at)

let mark_node generator (tr : Transform.t) { from; pick; _ } =
  let found = ref None in
  Node.nodes_between tr.doc ~from
    ~upto:(min (size tr.doc) (from + 400))
    (fun node pos _ ->
      if Option.is_none !found && pos >= from && has_type generator node "image" then found := Some (node, pos);
      Option.is_none !found);
  let toggle ((node : node), pos) =
    let mark = if pick mod 3 <> 0 then Generator.comment generator pick else Generator.mark generator "em" in
    if not (Mark.is_in_set mark node.marks) then Transform.add_node_mark tr pos mark
    else if pick land 64 <> 0 then
      Transform.remove_node_marks tr pos (fun other -> other.mark_type == mark.mark_type)
    else Transform.remove_node_mark tr pos mark
  in
  Option.iter toggle !found

let move _ (tr : Transform.t) { from; upto; far; _ } =
  let slice = copy tr.doc from upto in
  let target = anywhere tr.doc far in
  if Slice.size slice > 0 then begin
    let point = Option.value (Structure.drop_point tr.doc target slice) ~default:target in
    Replace_range.delete_range tr from upto;
    let pos = Mapping.map tr.mapping point in
    match slice with
    | { content = { nodes = [| node |]; _ }; open_start = 0; open_end = 0 } ->
        Replace_range.replace_range_with tr pos pos node
    | _ -> Replace_range.replace_range tr pos pos slice
  end

(* Steps that no command has checked, as a faulty or malicious peer would send them. *)
let raw generator (tr : Transform.t) { from; upto; far; pick; _ } =
  let structure = pick land 16 <> 0 in
  match pick mod 4 with
  | 0 ->
      let start = anywhere tr.doc far in
      let slice = Slice.of_range tr.doc start (after tr.doc start 30.) in
      Transform.step tr (Step.replace from upto slice ~structure)
  | 1 ->
      let stop = after tr.doc upto (far *. 40.) in
      let slice = Slice.of_node (Node_type.create (Generator.node_type generator "blockquote")) in
      Transform.step tr
        (Replace_around { from; upto = stop; gap_from = from; gap_upto = upto; slice; insert = 1; structure })
  | 2 ->
      let depth = Resolved_pos.depth (Resolved_pos.resolve tr.doc from) in
      Structure.split tr from ~levels:(min depth (1 + ((pick lsr 4) mod 3)))
  | _ ->
      let applies =
        match Node.node_at tr.doc from with
        | None | Some { body = Text _; _ } -> true
        | Some node -> has_type generator node "heading"
      in
      if applies then Transform.set_node_attribute tr from "level" (Json.string "x")
