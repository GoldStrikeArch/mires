(* nesting-graph.ts on a flat graph: a root node with an edge to every other node, which makes the
   graph connected for the ranker. *)

open Label

let tree_depths (g : layout_graph) =
  let depths = String_map.create () in
  let rec dfs v depth =
    Vec.iter (Graph.children g v) (fun child -> dfs child (depth + 1));
    String_map.set depths v depth
  in
  Vec.iter (Graph.children g Graph.root) (fun v -> dfs v 1);
  depths

let sum_weights (g : layout_graph) =
  let sum = ref 0 in
  Vec.iter (Graph.edges g) (fun e -> sum := !sum + (Graph.label g e).weight);
  !sum

let connect (g : layout_graph) root node_sep _weight v =
  if not (Vec.is_empty (Graph.children g v)) then Util.out_of_scope "clusters";
  if not (String.equal v root) then
    Graph.set_edge g root v None (Label.edge 0 ~minlen:node_sep)

let run (g : layout_graph) =
  let root = Util.add_dummy_node g Root (Label.node 0. 0.) "_root" in
  let depths = String_map.values (tree_depths g) in
  let height = Util.max_of depths - 1 in
  let node_sep = (2 * height) + 1 in
  g.label.nesting_root <- root;
  Vec.iter (Graph.edges g) (fun e ->
      let label = Graph.label g e in
      label.minlen <- label.minlen * node_sep);
  let weight = sum_weights g + 1 in
  Vec.iter (Graph.children g Graph.root) (fun v -> connect g root node_sep weight v);
  g.label.node_rank_factor <- node_sep

let cleanup (g : layout_graph) =
  Graph.remove_node g g.label.nesting_root;
  g.label.nesting_root <- "";
  Vec.iter (Graph.edges g) (fun e ->
      if (Graph.label g e).nesting_edge then Graph.remove_edge g e)
