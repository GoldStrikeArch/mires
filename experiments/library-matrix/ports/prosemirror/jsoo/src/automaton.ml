(* Compiles a content expression to an automaton: first a nondeterministic one, then the deterministic one that
   content is matched with. *)

open Model

(* [term] is None for an edge that consumes nothing. *)
type nfa_edge = { term : node_type option; mutable target : int }

(* The states as arrays of edges. The first is the entry, and the last the success state. The order of the edges is
   significant: it decides which content is generated to fill a node. *)
type nfa = nfa_edge Dynarray.t Dynarray.t

let unconnected = -1

let compile_nfa expression : nfa =
  let nfa = Dynarray.create () in
  let add_state () =
    Dynarray.add_last nfa (Dynarray.create ());
    Dynarray.length nfa - 1
  in
  let add_edge ?term ?(target = unconnected) from =
    let edge = { term; target } in
    Dynarray.add_last (Dynarray.get nfa from) edge;
    edge
  in
  let connect edges target = Array.iter (fun edge -> edge.target <- target) edges in
  (* Returns the edges that leave the compiled expression, for the caller to connect. *)
  let rec compile from : Content_expression.t -> nfa_edge array = function
    | Choice options -> Arrays.concat_map (compile from) options
    | Sequence parts -> compile_sequence from parts 0
    | Star inner ->
        let loop = add_state () in
        ignore (add_edge from ~target:loop);
        connect (compile loop inner) loop;
        [| add_edge loop |]
    | Plus inner ->
        let loop = add_state () in
        connect (compile from inner) loop;
        connect (compile loop inner) loop;
        [| add_edge loop |]
    | Optional inner ->
        let skip = add_edge from in
        Array.append [| skip |] (compile from inner)
    | Range { min; max; inner } ->
        let required = compile_times min inner from ~optional:false in
        let last =
          match max with
          | Some max -> compile_times (max - min) inner required ~optional:true
          | None ->
              connect (compile required inner) required;
              required
        in
        [| add_edge last |]
    | Name ty -> [| add_edge from ~term:ty |]
  and compile_sequence from parts i =
    let edges = compile from parts.(i) in
    if i = Array.length parts - 1 then edges
    else begin
      let next = add_state () in
      connect edges next;
      compile_sequence next parts (i + 1)
    end
  (* Returns the state after [count] repetitions. *)
  and compile_times count inner from ~optional =
    if count <= 0 then from
    else begin
      let next = add_state () in
      if optional then ignore (add_edge from ~target:next);
      connect (compile from inner) next;
      compile_times (count - 1) inner next ~optional
    end
  in
  let entry = add_state () in
  let edges = compile entry expression in
  connect edges (add_state ());
  nfa

let descending states =
  let sorted = Dynarray.to_array states in
  Array.sort (fun a b -> Int.compare b a) sorted;
  sorted

let contains states state = Dynarray.exists (Int.equal state) states

(* The states that [state] reaches through empty edges, in descending order. States with a single empty edge are left
   out, as they would only lead to duplicated states. *)
let reachable (nfa : nfa) state =
  let found = Dynarray.create () in
  let rec scan state =
    let edges = Dynarray.get nfa state in
    let is_empty edge = Option.is_none edge.term in
    if Dynarray.length edges = 1 && is_empty (Dynarray.get edges 0) then scan (Dynarray.get edges 0).target
    else begin
      Dynarray.add_last found state;
      Dynarray.iter (fun edge -> if is_empty edge && not (contains found edge.target) then scan edge.target) edges
    end
  in
  scan state;
  descending found

(* The states that [term] leads to, which are added when it has none yet. *)
let targets_of term out =
  match Dynarray.find_opt (fun (other, _) -> other == term) out with
  | Some (_, targets) -> targets
  | None ->
      let targets = Dynarray.create () in
      Dynarray.add_last out (term, targets);
      targets

let compile_dfa (nfa : nfa) =
  let labeled = String_table.create 16 in
  let label states = String.concat "," (Array.to_list (Array.map string_of_int states)) in
  let rec explore states =
    let out = Dynarray.create () in
    let add_edge { term; target } =
      let add term =
        let targets = targets_of term out in
        let add state = if not (contains targets state) then Dynarray.add_last targets state in
        Array.iter add (reachable nfa target)
      in
      Option.iter add term
    in
    Array.iter (fun state -> Dynarray.iter add_edge (Dynarray.get nfa state)) states;
    let success = Dynarray.length nfa - 1 in
    let valid_end = Array.exists (Int.equal success) states in
    let state = { valid_end; edges = [||]; wrappings = Dynarray.create () } in
    String_table.replace labeled (label states) state;
    state.edges <-
      Array.map
        (fun (accepts, targets) ->
          let targets = descending targets in
          match String_table.find_opt labeled (label targets) with
          | Some next -> { accepts; next }
          | None -> { accepts; next = explore targets })
        (Dynarray.to_array out);
    state
  in
  explore (reachable nfa 0)
