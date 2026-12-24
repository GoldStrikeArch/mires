(* order/: orders the nodes within each rank by barycenter sweeps over layer graphs. *)

open Label

type weight = { weight : int }

(* A layer graph shares the node labels of the layout graph; its label is its root node. *)
type layer_graph = (string, node, weight) Graph.t
type constraint_graph = (unit, unit, unit) Graph.t

(* The nodes of an earlier layout, which only dynamic layout passes. *)
type old_nodes = node String_map.t option

type constraint_ = { left : string; right : string }

let compare_by_old_order (old_nodes : old_nodes) (_ : node) (_ : node) =
  match old_nodes with None -> 0 | Some _ -> Util.out_of_scope "dynamic layouts"

(* init-order.ts *)

let init_order (g : layout_graph) old_nodes =
  let visited = String_set.create () in
  let simple_nodes =
    Vec.filter (Graph.nodes g) (fun v -> Vec.is_empty (Graph.children g v))
  in
  let max_rank = Util.max_of (Vec.map simple_nodes (fun v -> (Graph.node g v).rank)) in
  let layers = Vec.init (max_rank + 1) (fun _ -> Vec.create ()) in
  let rec dfs v =
    if not (String_set.mem visited v) then begin
      String_set.add visited v;
      Vec.push (Vec.get layers (Graph.node g v).rank) v;
      let successors = Vec.copy (Graph.successors g v) in
      Vec.sort successors (fun a b ->
          compare_by_old_order old_nodes (Graph.node g a) (Graph.node g b));
      Vec.iter successors (fun w -> dfs w)
    end
  in
  Vec.sort simple_nodes (fun a b -> (Graph.node g a).rank - (Graph.node g b).rank);
  Vec.iter simple_nodes (fun v -> dfs v);
  layers

(* cross-count.ts *)

type south_entry = { pos : int; weight : int }

let two_layer_cross_count (g : layout_graph) north south =
  let south_pos = String_map.create () in
  Vec.iteri south (fun v i -> String_map.set south_pos v i);
  let south_entries =
    Vec.flat_map north (fun v ->
        let entries =
          Vec.map (Graph.out_edges g v) (fun e ->
              { pos = String_map.find south_pos e.w; weight = (Graph.label g e).weight })
        in
        Vec.sort entries (fun a b -> a.pos - b.pos);
        entries)
  in
  let first_index = ref 1 in
  while !first_index < Vec.length south do
    first_index := !first_index lsl 1
  done;
  let tree = Array.make ((2 * !first_index) - 1) 0 in
  let first_index = !first_index - 1 in
  let crossings = ref 0 in
  for i = 0 to Vec.length south_entries - 1 do
    let { pos; weight } = Vec.get south_entries i in
    let index = ref (pos + first_index) in
    Array.unsafe_set tree !index (Array.unsafe_get tree !index + weight);
    let weight_sum = ref 0 in
    while !index > 0 do
      if !index land 1 = 1 then
        weight_sum := !weight_sum + Array.unsafe_get tree (!index + 1);
      index := (!index - 1) asr 1;
      Array.unsafe_set tree !index (Array.unsafe_get tree !index + weight)
    done;
    crossings := !crossings + (weight * !weight_sum)
  done;
  !crossings

let cross_count (g : layout_graph) layering =
  let crossings = ref 0 in
  for i = 1 to Vec.length layering - 1 do
    crossings :=
      !crossings + two_layer_cross_count g (Vec.get layering (i - 1)) (Vec.get layering i)
  done;
  !crossings

(* barycenter.ts. A node without edges into the fixed layer has no barycenter and weight 0. *)

type barycenter_entry = {
  v : string;
  mutable barycenter : float option;
  mutable weight : int;
}

let barycenter (g : layer_graph) movable =
  Vec.map movable (fun v ->
      let edges = Graph.in_edges g v in
      if Vec.is_empty edges then { v; barycenter = None; weight = 0 }
      else begin
        let sum = ref 0 and total = ref 0 in
        for i = 0 to Vec.length edges - 1 do
          let e = Vec.get edges i in
          let { weight } : weight = Graph.label g e in
          sum := !sum + (weight * (Graph.node g e.v).order);
          total := !total + weight
        done;
        let barycenter = float_of_int !sum /. float_of_int !total in
        { v; barycenter = Some barycenter; weight = !total }
      end)

(* resolve-conflicts.ts *)

type conflict_entry = {
  mutable indegree : int;
  ins : conflict_entry Vec.t;
  outs : conflict_entry Vec.t;
  mutable vs : string Vec.t;
  mutable i : int;
  mutable barycenter : float option;
  mutable weight : int;
  mutable merged : bool;
}

type sort_entry = {
  mutable vs : string Vec.t;
  i : int;
  barycenter : float option;
  weight : int;
}

let merge_entries (target : conflict_entry) (source : conflict_entry) =
  let sum = ref 0. and weight = ref 0 in
  let add (entry : conflict_entry) =
    match entry.barycenter with
    | Some barycenter when entry.weight <> 0 ->
      sum := !sum +. (barycenter *. float_of_int entry.weight);
      weight := !weight + entry.weight
    | _ -> ()
  in
  add target;
  add source;
  target.vs <- Vec.concat source.vs target.vs;
  target.barycenter <- Some (!sum /. float_of_int !weight);
  target.weight <- !weight;
  if source.i < target.i then target.i <- source.i;
  source.merged <- true

let do_resolve_conflicts source_set =
  let entries = Vec.create () in
  let handle_in (v_entry : conflict_entry) (u_entry : conflict_entry) =
    if not u_entry.merged then
      match (u_entry.barycenter, v_entry.barycenter) with
      | Some u, Some v when u < v -> ()
      | _ -> merge_entries v_entry u_entry
  in
  let handle_out (v_entry : conflict_entry) (w_entry : conflict_entry) =
    Vec.push w_entry.ins v_entry;
    w_entry.indegree <- w_entry.indegree - 1;
    if w_entry.indegree = 0 then Vec.push source_set w_entry
  in
  while not (Vec.is_empty source_set) do
    let entry : conflict_entry = Vec.pop source_set in
    Vec.push entries entry;
    Vec.reverse entry.ins;
    Vec.iter entry.ins (fun u_entry -> handle_in entry u_entry);
    Vec.iter entry.outs (fun w_entry -> handle_out entry w_entry)
  done;
  Vec.map
    (Vec.filter entries (fun (entry : conflict_entry) -> not entry.merged))
    (fun { vs; i; barycenter; weight; _ } : sort_entry -> { vs; i; barycenter; weight })

let resolve_conflicts entries (constraints : constraint_graph) =
  let mapped = String_map.create () in
  Vec.iteri entries (fun ({ v; barycenter; weight } : barycenter_entry) i ->
      String_map.set mapped v
        {
          indegree = 0;
          ins = Vec.create ();
          outs = Vec.create ();
          vs = Vec.singleton v;
          i;
          barycenter;
          weight;
          merged = false;
        });
  Vec.iter (Graph.edges constraints) (fun e ->
      match (String_map.find_opt mapped e.v, String_map.find_opt mapped e.w) with
      | Some entry_v, Some entry_w ->
        entry_w.indegree <- entry_w.indegree + 1;
        Vec.push entry_v.outs entry_w
      | _ -> ());
  do_resolve_conflicts
    (Vec.filter (String_map.values mapped) (fun entry -> entry.indegree = 0))

(* sort.ts *)

type sorted = { vs : string Vec.t; barycenter : float option; weight : int }

let rec consume_unsortable vs (unsortable : sort_entry Vec.t) index =
  if Vec.is_empty unsortable then index
  else begin
    let last = Vec.last unsortable in
    if last.i > index then index
    else begin
      ignore (Vec.pop unsortable);
      Vec.push vs last.vs;
      consume_unsortable vs unsortable (index + 1)
    end
  end

let compare_with_old_order (g : layer_graph) old_nodes bias_right (a : sort_entry) (b : sort_entry)
    =
  match (a.barycenter, b.barycenter) with
  | Some x, Some y when x < y -> -1
  | Some x, Some y when x > y -> 1
  | _ ->
    let by_old_order =
      compare_by_old_order old_nodes
        (Graph.node g (Vec.get a.vs 0))
        (Graph.node g (Vec.get b.vs 0))
    in
    if by_old_order <> 0 then by_old_order else if bias_right then b.i - a.i else a.i - b.i

let sort (entries : sort_entry Vec.t) reversed_pairs old_nodes g bias_right : sorted =
  let sortable = Vec.create () and unsortable = Vec.create () in
  Vec.iter entries (fun (entry : sort_entry) ->
      Vec.push (if Option.is_some entry.barycenter then sortable else unsortable) entry);
  Vec.sort unsortable (fun (a : sort_entry) (b : sort_entry) -> b.i - a.i);
  Vec.sort sortable (fun a b -> compare_with_old_order g old_nodes bias_right a b);
  String_map.iter reversed_pairs (fun entry key ->
      let index =
        Vec.find_index sortable (fun (entry : sort_entry) -> String.equal (Vec.get entry.vs 0) key)
      in
      Vec.insert sortable (index + 1) entry);
  let vs = Vec.create () in
  let sum = ref 0. and weight = ref 0 in
  let vs_index = ref (consume_unsortable vs unsortable 0) in
  Vec.iter sortable (fun (entry : sort_entry) ->
      vs_index := !vs_index + Vec.length entry.vs;
      Vec.push vs entry.vs;
      sum := !sum +. (Option.get entry.barycenter *. float_of_int entry.weight);
      weight := !weight + entry.weight;
      vs_index := consume_unsortable vs unsortable !vs_index);
  {
    vs = Vec.flatten vs;
    barycenter = (if !weight <> 0 then Some (!sum /. float_of_int !weight) else None);
    weight = !weight;
  }

(* sort-subgraph.ts *)

let merge_barycenters (target : barycenter_entry) (other : sorted) =
  match (target.barycenter, other.barycenter) with
  | Some x, Some y ->
    let weight = target.weight + other.weight in
    target.barycenter <-
      Some
        (((x *. float_of_int target.weight) +. (y *. float_of_int other.weight))
        /. float_of_int weight);
    target.weight <- weight
  | None, Some _ ->
    target.barycenter <- other.barycenter;
    target.weight <- other.weight
  | _, None -> ()

let expand_subgraphs entries (subgraphs : sorted String_map.t) =
  Vec.iter entries (fun (entry : sort_entry) ->
      entry.vs <-
        Vec.flat_map entry.vs (fun v ->
            match String_map.find_opt subgraphs v with
            | Some { vs; _ } -> vs
            | None -> Vec.singleton v))

let same_edge (a : node) (b : node) =
  match (a.edge_obj, b.edge_obj) with
  | Some a, Some b -> String.equal a.v b.v && String.equal a.w b.w
  | _ -> false

(* Takes one of two dummies of antiparallel edges out of [entries] when they tie, and returns the
   taken entries by the node that each follows. *)
let take_reversed_pairs (g : layer_graph) (entries : sort_entry Vec.t) =
  let reversed_pairs = String_map.create () in
  let i = ref 0 in
  while !i < Vec.length entries do
    let entry_i = Vec.get entries !i in
    let taken = ref false in
    let j = ref (!i + 1) in
    while (not !taken) && !j < Vec.length entries do
      let entry_j = Vec.get entries !j in
      begin match (entry_i.barycenter, entry_j.barycenter) with
      | Some x, Some y when x <> 0. && x = y ->
        let name_i = Vec.get entry_i.vs 0 and name_j = Vec.get entry_j.vs 0 in
        let node_i = Graph.node g name_i and node_j = Graph.node g name_j in
        if node_i.dummy = Edge && node_j.dummy = Edge && same_edge node_i node_j then begin
          if (Option.get node_i.edge_label).reversed then begin
            String_map.set reversed_pairs name_j entry_i;
            Vec.remove entries !i;
            taken := true
          end
          else if not (String_map.mem reversed_pairs name_i) then begin
            String_map.set reversed_pairs name_i entry_j;
            Vec.remove entries !j;
            decr j
          end
        end
      | _ -> ()
      end;
      incr j
    done;
    if not !taken then incr i
  done;
  reversed_pairs

let rec sort_subgraph (g : layer_graph) v constraints old_nodes bias_right : sorted =
  let movable = Graph.children g v in
  if Option.is_some (Graph.node g v).min_rank then Util.out_of_scope "clusters";
  let subgraphs = String_map.create () in
  let barycenters = barycenter g movable in
  Vec.iter barycenters (fun (entry : barycenter_entry) ->
      if not (Vec.is_empty (Graph.children g entry.v)) then begin
        let result = sort_subgraph g entry.v constraints old_nodes bias_right in
        String_map.set subgraphs entry.v result;
        merge_barycenters entry result
      end);
  let entries = resolve_conflicts barycenters constraints in
  expand_subgraphs entries subgraphs;
  let reversed_pairs = take_reversed_pairs g entries in
  sort entries reversed_pairs old_nodes g bias_right

(* build-layer-graph.ts *)

let no_label = Label.node 0. 0.

let rec create_root_node (g : layout_graph) =
  let v = Util.unique_id "_root" in
  if Graph.has_node g v then create_root_node g else v

(* The nodes of one rank, with their edges to the fixed layer collapsed into edges that point at
   them. The root and the nodes of the fixed layer get their labels by default. *)
let build_layer_graph (g : layout_graph) rank edges_of nodes_with_rank : layer_graph =
  let root = create_root_node g in
  let result =
    Graph.create ~compound:true
      ~default_node_label:(fun v -> String_map.find_or g.nodes v no_label)
      root
  in
  Vec.iter nodes_with_rank (fun v ->
      let node = Graph.node g v in
      if Option.is_some node.min_rank then Util.out_of_scope "clusters";
      if node.rank = rank then begin
        Graph.ensure_node result v;
        Graph.set_parent result v (Option.value (Graph.parent g v) ~default:root);
        Vec.iter (edges_of g v) (fun (e : Graph.edge) ->
            let u = if String.equal e.v v then e.w else e.v in
            let { weight } : weight = Graph.edge_or result u v { weight = 0 } in
            Graph.set_edge result u v None { weight = (Graph.label g e).weight + weight })
      end);
  result

let build_layer_graphs (g : layout_graph) ranks edges_of =
  let nodes_by_rank = Vec.create () in
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      if node.rank <> no_rank then begin
        while Vec.length nodes_by_rank <= node.rank do
          Vec.push nodes_by_rank (Vec.create ())
        done;
        Vec.push (Vec.get nodes_by_rank node.rank) v
      end;
      if Option.is_some node.min_rank then Util.out_of_scope "clusters");
  Vec.map ranks (fun rank -> build_layer_graph g rank edges_of (Vec.get nodes_by_rank rank))

(* add-subgraph-constraints.ts *)

let add_subgraph_constraints (g : layer_graph) (constraints : constraint_graph) vs =
  let previous = String_map.create () in
  let root_previous = ref None in
  Vec.iter vs (fun v ->
      let rec climb = function
        | None -> ()
        | Some child -> (
          let parent = Graph.parent g child in
          let previous_child =
            match parent with
            | Some parent ->
              let previous_child = String_map.find_opt previous parent in
              String_map.set previous parent child;
              previous_child
            | None ->
              let previous_child = !root_previous in
              root_previous := Some child;
              previous_child
          in
          match previous_child with
          | Some previous_child when not (String.equal previous_child child) ->
            Graph.set_edge constraints previous_child child None ()
          | _ -> climb parent)
      in
      climb (Graph.parent g v))

(* index.ts *)

let sweep_layer_graphs layer_graphs bias_right constraints old_nodes =
  let constraint_graph = Graph.create ~default_node_label:(fun _ -> ()) () in
  Vec.iter layer_graphs (fun (lg : layer_graph) ->
      Vec.iter constraints (fun { left; right } ->
          Graph.set_edge constraint_graph left right None ());
      let { vs; _ } = sort_subgraph lg lg.label constraint_graph old_nodes bias_right in
      Vec.iteri vs (fun v i -> (Graph.node lg v).order <- i);
      add_subgraph_constraints lg constraint_graph vs)

let assign_order (g : layout_graph) layering =
  Vec.iter layering (fun layer -> Vec.iteri layer (fun v i -> (Graph.node g v).order <- i))

let run (g : layout_graph) constraints old_nodes =
  let max_rank = Util.max_rank g in
  let down_layer_graphs = build_layer_graphs g (Vec.range 1 (max_rank + 1) 1) Graph.in_edges in
  let up_layer_graphs = build_layer_graphs g (Vec.range max_rank (-1) (-1)) Graph.out_edges in
  let layering = init_order g old_nodes in
  assign_order g layering;
  let best = ref layering and best_crossings = ref max_int in
  let i = ref 0 and last_best = ref 0 in
  while !last_best < 4 do
    sweep_layer_graphs
      (if !i land 1 = 1 then down_layer_graphs else up_layer_graphs)
      (!i land 3 >= 2) constraints old_nodes;
    let layering = Util.build_layer_matrix g in
    let crossings = cross_count g layering in
    if crossings < !best_crossings then begin
      last_best := 0;
      best := Vec.copy layering;
      best_crossings := crossings
    end
    else if crossings = !best_crossings then
      best := Vec.map layering (fun layer -> Vec.copy layer);
    incr i;
    incr last_best
  done;
  assign_order g !best
