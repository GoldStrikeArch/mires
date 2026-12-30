open Model

let match_type state ty =
  let rec find i =
    if i = Array.length state.edges then None
    else
      let { accepts; next } = state.edges.(i) in
      if accepts == ty then Some next else find (i + 1)
  in
  find 0

let match_fragment ?(start = 0) ?stop state fragment =
  let stop = Option.value stop ~default:(Fragment.child_count fragment) in
  let rec go state i =
    if i >= stop then Some state
    else match match_type state (Fragment.child fragment i).node_type with Some next -> go next (i + 1) | None -> None
  in
  go state start

let has_inline_content state = Array.length state.edges > 0 && is_inline state.edges.(0).accepts

(* Whether there is a type that both accept next. *)
let compatible a b = Array.exists (fun { accepts; _ } -> Option.is_some (match_type b accepts)) a.edges

let compatible_content (a : node_type) (b : node_type) = a == b || compatible a.content_match b.content_match
let join separator texts = String.concat separator (Array.to_list texts)

let to_text state =
  let seen = Dynarray.create () in
  let rec scan state =
    Dynarray.add_last seen state;
    Array.iter (fun { next; _ } -> if not (Dynarray.exists (( == ) next) seen) then scan next) state.edges
  in
  scan state;
  let states = Dynarray.to_array seen in
  let index state = Option.get (Array.find_index (( == ) state) states) in
  let edge { accepts; next } = Printf.sprintf "%s->%d" accepts.name (index next) in
  let line i { valid_end; edges; _ } =
    Printf.sprintf "%d%s %s" i (if valid_end then "*" else " ") (join ", " (Array.map edge edges))
  in
  join "\n" (Array.mapi line states)

let check_for_dead_ends source state =
  let check { valid_end; edges; _ } =
    if (not valid_end) && not (Array.exists (fun { accepts; _ } -> is_generatable accepts) edges) then
      let names = join ", " (Array.map (fun { accepts; _ } -> accepts.name) edges) in
      Content_expression.fail source
        (Printf.sprintf
           "Only non-generatable nodes (%s) in a required position (see https://prosemirror.net/docs/guide/#generatable)"
           names)
  in
  let work = Dynarray.of_array [| state |] in
  let rec go i =
    if i < Dynarray.length work then begin
      let state = Dynarray.get work i in
      Array.iter
        (fun { next; _ } -> if not (Dynarray.exists (( == ) next) work) then Dynarray.add_last work next)
        state.edges;
      check state;
      go (i + 1)
    end
  in
  go 0

let parse source node_types =
  match Content_expression.parse source node_types with
  | None -> empty_match
  | Some expression ->
      let state = Automaton.compile_dfa (Automaton.compile_nfa expression) in
      check_for_dead_ends source state;
      state

(* A step of the search for a wrapping: a state, and the type and the step that led to it. *)
type active = { state : content_match; via : (node_type * active) option }

let types_to active =
  let types = Dynarray.create () in
  let rec follow { via; _ } =
    match via with
    | Some (ty, previous) ->
        follow previous;
        Dynarray.add_last types ty
    | None -> ()
  in
  follow active;
  Dynarray.to_array types

(* The shortest list of node types that [target] can be wrapped in to fit here. *)
let compute_wrapping state target =
  let seen = String_table.create 16 in
  let rec search active =
    if Array.length active = 0 then None
    else
      let current = active.(0) in
      if Option.is_some (match_type current.state target) then Some (types_to current)
      else
        let reach { accepts = ty; next } =
          let reachable = Option.is_none current.via || next.valid_end in
          if is_leaf ty || has_required_attrs ty || String_table.mem seen ty.name || not reachable then None
          else begin
            String_table.replace seen ty.name ();
            Some { state = ty.content_match; via = Some (ty, current) }
          end
        in
        let rest = Array.sub active 1 (Array.length active - 1) in
        search (Array.append rest (Arrays.filter_map reach current.state.edges))
  in
  search [| { state; via = None } |]

let find_wrapping state target =
  let rec find i =
    if i = Dynarray.length state.wrappings then begin
      let wrapping = compute_wrapping state target in
      Dynarray.add_last state.wrappings (target, wrapping);
      wrapping
    end
    else
      let ty, wrapping = Dynarray.get state.wrappings i in
      if ty == target then wrapping else find (i + 1)
  in
  find 0
