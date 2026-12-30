open Model

let mix h v = (h * 31) + v

let text h text =
  let rec go h i = if i = Text.length text then h else go (mix h (Text.unit_at text i)) (i + 1) in
  go h 0

(* Names are ASCII, so their bytes are their UTF-16 units. *)
let name h name = String.fold_left (fun h char -> mix h (Char.code char)) h name
let value h = function Json.Number value -> mix h value | String value -> text h value | _ -> mix h 7
let attrs h attrs = Name_map.fold (fun h attr attr_value -> value (name h attr) attr_value) h attrs
let mark h { mark_type; mark_attrs } = attrs (name h mark_type.mark_name) mark_attrs

let rec node h { node_type; attrs = node_attrs; marks; body } =
  let h = Array.fold_left mark (attrs (name h node_type.name) node_attrs) marks in
  match body with Text content -> text h content | Children content -> fragment h content

and fragment h content = Array.fold_left node (mix h (Fragment.child_count content)) content.nodes

let slice h { Slice.content; open_start; open_end } = mix (mix (fragment h content) open_start) open_end

let rec step h (step : Step.t) =
  let range h { Step_map.start; old_size; new_size } = mix (mix (mix h start) old_size) new_size in
  let h = Array.fold_left range (name h (Step.id step)) (Step.to_map step).ranges in
  match step with
  | Replace { from; upto; slice = replaced; _ } | Replace_around { from; upto; slice = replaced; _ } ->
      mix (mix (slice h replaced) from) upto
  | Inline_mark { from; upto; mark = changed; _ } -> mix (mix (mark h changed) from) upto
  | Mark_set steps -> Array.fold_left inline_mark h steps
  | Node_mark { pos; mark = changed; _ } -> mix (mark h changed) pos
  | Attr { attr; value = changed; _ } | Doc_attr { attr; value = changed } -> value (name h attr) changed

and inline_mark h mark_step = step h (Inline_mark mark_step)
