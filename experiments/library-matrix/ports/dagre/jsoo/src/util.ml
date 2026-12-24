(* util.ts *)

open Label

(* The original's tests for clusters and for an earlier layout are kept; the branches behind them
   are outside the contract. *)
let out_of_scope what = failwith (what ^ " are not part of this port")

(* The module's counter for generated names; every run of the program starts it again. *)
let id_counter = ref 0

let unique_id prefix =
  incr id_counter;
  prefix ^ string_of_int !id_counter

let add_dummy_node (g : layout_graph) dummy (node : node) name =
  let v = ref name in
  while Graph.has_node g !v do
    v := unique_id name
  done;
  node.dummy <- dummy;
  Graph.set_node g !v node;
  !v

let min_of ranks =
  let result = ref max_int in
  for i = 0 to Vec.length ranks - 1 do
    let rank : int = Vec.get ranks i in
    if rank < !result then result := rank
  done;
  !result

let max_of ranks =
  let result = ref min_int in
  for i = 0 to Vec.length ranks - 1 do
    let rank : int = Vec.get ranks i in
    if rank > !result then result := rank
  done;
  !result

let max_rank (g : (_, node, _) Graph.t) =
  max_of
    (Vec.map (Graph.nodes g) (fun v ->
         let { rank; _ } : node = Graph.node g v in
         if rank = no_rank then 0 else rank))

(* The nodes by rank and order. *)
let build_layer_matrix (g : (_, node, _) Graph.t) =
  let layering = Vec.init (max_rank g + 1) (fun _ -> Vec.create ()) in
  Vec.iter (Graph.nodes g) (fun v ->
      let node : node = Graph.node g v in
      if node.rank <> no_rank then Vec.put (Vec.get layering node.rank) node.order v ~hole:"");
  layering

let normalize_ranks (g : layout_graph) =
  let min =
    min_of
      (Vec.map (Graph.nodes g) (fun v ->
           let { rank; _ } : node = Graph.node g v in
           if rank = no_rank then max_int else rank))
  in
  Vec.iter (Graph.nodes g) (fun v ->
      let node : node = Graph.node g v in
      if node.rank <> no_rank then node.rank <- node.rank - min)

let remove_empty_ranks (g : layout_graph) =
  let ranks =
    Vec.filter
      (Vec.map (Graph.nodes g) (fun v -> (Graph.node g v).rank))
      (fun rank -> rank <> no_rank)
  in
  let offset = min_of ranks in
  let layers = Vec.create () in
  Vec.iter (Graph.nodes g) (fun v ->
      let rank = (Graph.node g v).rank - offset in
      while Vec.length layers <= rank do
        Vec.push layers None
      done;
      match Vec.get layers rank with
      | Some layer -> Vec.push layer v
      | None -> Vec.set layers rank (Some (Vec.singleton v)));
  let delta = ref 0 in
  let node_rank_factor = g.label.node_rank_factor in
  Vec.iteri layers (fun layer i ->
      match layer with
      | None -> if i mod node_rank_factor <> 0 then decr delta
      | Some vs ->
        if !delta <> 0 then
          Vec.iter vs (fun v ->
              let node = Graph.node g v in
              node.rank <- node.rank + !delta))

let as_non_compound_graph (g : layout_graph) : layout_graph =
  let simplified =
    Graph.create ~multigraph:g.multigraph ~default_node_label:Graph.no_default g.label
  in
  Vec.iter (Graph.nodes g) (fun v ->
      if Vec.is_empty (Graph.children g v) then Graph.set_node simplified v (Graph.node g v));
  Vec.iter (Graph.edges g) (fun e ->
      Graph.set_edge simplified e.v e.w e.name (Graph.label g e));
  simplified

(* The point where the line from the centre of the rectangle to the point crosses its border. *)
let intersect_rect (rect : node) (point : point) : point =
  let { x; y; _ } : node = rect in
  let dx = point.x -. x and dy = point.y -. y in
  let w = rect.width /. 2. and h = rect.height /. 2. in
  if dx = 0. && dy = 0. then
    failwith "Not possible to find intersection inside of the rectangle";
  if dx = 0. || Float.abs dy *. w > Float.abs dx *. h then begin
    let h = if dy < 0. then -.h else h in
    { x = x +. (h *. dx /. dy); y = y +. h }
  end
  else begin
    let w = if dx < 0. then -.w else w in
    { x = x +. w; y = y +. (w *. dy /. dx) }
  end
