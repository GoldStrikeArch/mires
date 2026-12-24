(* rank/: the network simplex ranker (util.ts, feasible-tree.ts, network-simplex.ts). *)

type weighted = { weight : int; minlen : int }

(* The ranked graph shares the node labels of the layout graph. *)
type graph = (Label.graph, Label.node, weighted) Graph.t

(* [parent] is "" at the root of the tree. *)
type tree_node = { mutable low : int; mutable lim : int; mutable parent : string }
type tree_edge = { mutable cutvalue : int }
type tree = (unit, tree_node, tree_edge) Graph.t

let tree_node () = { low = 0; lim = 0; parent = "" }

let simplify (g : Label.layout_graph) : graph =
  let simplified = Graph.create ~default_node_label:Graph.no_default g.label in
  Vec.iter (Graph.nodes g) (fun v -> Graph.set_node simplified v (Graph.node g v));
  Vec.iter (Graph.edges g) (fun e ->
      let simple = Graph.edge_or simplified e.v e.w { weight = 0; minlen = 1 } in
      let label = Graph.label g e in
      Graph.set_edge simplified e.v e.w None
        {
          weight = simple.weight + label.weight;
          minlen = (if simple.minlen > label.minlen then simple.minlen else label.minlen);
        });
  simplified

let longest_path (g : graph) =
  let visited = String_set.create () in
  let rec dfs v =
    let label = Graph.node g v in
    if String_set.mem visited v then label.rank
    else begin
      String_set.add visited v;
      let lens = Vec.map (Graph.out_edges g v) (fun e -> dfs e.w - (Graph.label g e).minlen) in
      let rank = Util.min_of lens in
      let rank = if rank = max_int then 0 else rank in
      label.rank <- rank;
      rank
    end
  in
  Vec.iter (Graph.sources g) (fun v -> ignore (dfs v))

let slack (g : graph) (e : Graph.edge) =
  (Graph.node g e.w).rank - (Graph.node g e.v).rank - (Graph.label g e).minlen

(* Grows the tree with tight edges and returns its size. *)
let tight_tree (tree : tree) (g : graph) =
  let rec dfs v =
    let edges = Graph.node_edges g v in
    for i = 0 to Vec.length edges - 1 do
      let e : Graph.edge = Vec.get edges i in
      let w = if String.equal v e.v then e.w else e.v in
      if (not (Graph.has_node tree w)) && slack g e = 0 then begin
        Graph.set_node tree w (tree_node ());
        Graph.set_edge tree v w None { cutvalue = 0 };
        dfs w
      end
    done
  in
  Vec.iter (Graph.nodes tree) (fun v -> dfs v);
  tree.node_count

(* The first edge of least slack with exactly one end in the tree. *)
let find_min_slack_edge (tree : tree) (g : graph) =
  let edges = Graph.edges g in
  let least = ref max_int and found = ref None in
  for i = 0 to Vec.length edges - 1 do
    let e : Graph.edge = Vec.get edges i in
    if Graph.has_node tree e.v <> Graph.has_node tree e.w then begin
      let slack = slack g e in
      if slack < !least then begin
        least := slack;
        found := Some e
      end
    end
  done;
  !found

let shift_ranks (tree : tree) (g : graph) delta =
  Vec.iter (Graph.nodes tree) (fun v ->
      let node = Graph.node g v in
      node.rank <- node.rank + delta)

let feasible_tree (g : graph) : tree =
  let tree = Graph.create ~directed:false ~default_node_label:Graph.no_default () in
  let start = Vec.get (Graph.nodes g) 0 in
  let size = g.node_count in
  Graph.set_node tree start (tree_node ());
  let searching = ref true in
  while !searching && tight_tree tree g < size do
    match find_min_slack_edge tree g with
    | Some e ->
      let delta = if Graph.has_node tree e.v then slack g e else -slack g e in
      shift_ranks tree g delta
    | None -> searching := false
  done;
  tree

(* Numbers the tree in postorder: [lim] is a node's number and [low] the least in its subtree. *)
let init_low_lim_values (tree : tree) =
  let visited = String_set.create () in
  let rec assign next_lim v parent =
    let low = next_lim in
    let label = Graph.node tree v in
    String_set.add visited v;
    let lim = ref next_lim in
    let neighbors = Graph.neighbors tree v in
    for i = 0 to Vec.length neighbors - 1 do
      let w = Vec.get neighbors i in
      if not (String_set.mem visited w) then lim := assign !lim w v
    done;
    label.low <- low;
    label.lim <- !lim;
    label.parent <- parent;
    !lim + 1
  in
  ignore (assign 1 (Vec.get (Graph.nodes tree) 0) "")

let calc_cut_value (tree : tree) (g : graph) child =
  let parent = (Graph.node tree child).parent in
  let tail_edge = Graph.edge g child parent in
  let child_is_tail = Option.is_some tail_edge in
  let graph_edge =
    match tail_edge with Some edge -> edge | None -> Option.get (Graph.edge g parent child)
  in
  let cut_value = ref graph_edge.weight in
  let in_edges = Graph.in_edges g child in
  let out_edges = Graph.out_edges g child in
  let in_count = Vec.length in_edges in
  for i = 0 to in_count + Vec.length out_edges - 1 do
    let e : Graph.edge =
      if i < in_count then Vec.get in_edges i else Vec.get out_edges (i - in_count)
    in
    let is_out_edge = String.equal e.v child in
    (* A self edge is counted once. *)
    if not (i >= in_count && String.equal e.w child) then begin
      let other = if is_out_edge then e.w else e.v in
      if not (String.equal other parent) then begin
        let points_to_head = Bool.equal is_out_edge child_is_tail in
        let other_weight = (Graph.label g e).weight in
        cut_value := !cut_value + if points_to_head then other_weight else -other_weight;
        match Graph.edge tree child other with
        | Some { cutvalue } ->
          cut_value := !cut_value + if points_to_head then -cutvalue else cutvalue
        | None -> ()
      end
    end
  done;
  !cut_value

let assign_cut_value (tree : tree) (g : graph) child =
  let { parent; _ } = Graph.node tree child in
  let edge = Option.get (Graph.edge tree child parent) in
  edge.cutvalue <- calc_cut_value tree g child

let init_cut_values (tree : tree) (g : graph) =
  let visited = Graph.postorder tree (Graph.nodes tree) in
  Vec.iter
    (Vec.slice visited 0 (Vec.length visited - 1))
    (fun v -> assign_cut_value tree g v)

let leave_edge (tree : tree) =
  Vec.find (Graph.edges tree) (fun e -> (Graph.label tree e).cutvalue < 0)

let is_descendant v_label root_label =
  root_label.low <= v_label.lim && v_label.lim <= root_label.lim

let enter_edge (tree : tree) (g : graph) (e : Graph.edge) =
  let forward = Graph.has_edge g e.v e.w in
  let v_label = Graph.node tree (if forward then e.v else e.w) in
  let w_label = Graph.node tree (if forward then e.w else e.v) in
  let flip = v_label.lim > w_label.lim in
  let tail_label = if flip then w_label else v_label in
  let candidates =
    Vec.filter (Graph.edges g) (fun e ->
        Bool.equal flip (is_descendant (Graph.node tree e.v) tail_label)
        && not (Bool.equal flip (is_descendant (Graph.node tree e.w) tail_label)))
  in
  let best = ref (Vec.get candidates 0) in
  for i = 1 to Vec.length candidates - 1 do
    let e = Vec.get candidates i in
    if slack g e < slack g !best then best := e
  done;
  !best

let update_ranks (tree : tree) (g : graph) =
  match Vec.find (Graph.nodes tree) (fun v -> String.equal (Graph.node tree v).parent "") with
  | None -> ()
  | Some root ->
    let vs = Graph.preorder tree (Vec.singleton root) in
    Vec.iter
      (Vec.slice vs 1 (Vec.length vs))
      (fun v ->
        let { parent; _ } = Graph.node tree v in
        let delta =
          match Graph.edge g v parent with
          | Some { minlen; _ } -> -minlen
          | None -> (Option.get (Graph.edge g parent v)).minlen
        in
        (Graph.node g v).rank <- (Graph.node g parent).rank + delta)

let exchange_edges (tree : tree) (g : graph) (leaving : Graph.edge) (entering : Graph.edge) =
  Graph.remove_edge tree leaving;
  Graph.set_edge tree entering.v entering.w None { cutvalue = 0 };
  init_low_lim_values tree;
  init_cut_values tree g;
  update_ranks tree g

let rec improve tree g =
  match leave_edge tree with
  | Some e ->
    exchange_edges tree g e (enter_edge tree g e);
    improve tree g
  | None -> ()

let network_simplex (g : Label.layout_graph) =
  let g = simplify g in
  longest_path g;
  let tree = feasible_tree g in
  init_low_lim_values tree;
  init_cut_values tree g;
  improve tree g
