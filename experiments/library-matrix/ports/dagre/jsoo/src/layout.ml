(* layout.ts for flat graphs: copies the caller's graph, runs the passes and writes the result
   back. *)

open Label

type node_label = {
  width : float;
  height : float;
  mutable x : float;
  mutable y : float;
  mutable rank : int;
  mutable order : int;
}

type edge_label = {
  weight : int;
  minlen : int option;
  width : float option;
  height : float option;
  labelpos : side option;
  mutable points : point Vec.t option;
  mutable x : float option;
  mutable y : float option;
}

type result = { graph : layout_graph; raw_nodes : node String_map.t }

type graph_label = {
  rankdir : string;
  nodesep : float;
  ranksep : float;
  marginx : float;
  marginy : float;
  mutable width : float;
  mutable height : float;
  mutable previous : result option;
      (** The last layout of this graph, which the original keeps in a weak map. *)
}

type input_graph = (graph_label, node_label, edge_label) Graph.t

(* [edgesep], [rankalign] and [align] keep dagre's defaults. *)
type options = { core_path : string Vec.t option; constraints : Order.constraint_ Vec.t }

let build_layout_graph (input : input_graph) : layout_graph =
  let { rankdir; nodesep; ranksep; marginx; marginy; _ } : graph_label = input.label in
  let g =
    Graph.create ~multigraph:true ~compound:true ~default_node_label:Graph.no_default
      {
        rankdir;
        rankalign = Middle;
        align = None;
        nodesep;
        edgesep = 20.;
        ranksep;
        marginx;
        marginy;
        dummy_chains = Vec.create ();
        nesting_root = "";
        node_rank_factor = 1;
        max_rank = 0;
        layout_width = 0.;
        layout_height = 0.;
      }
  in
  Vec.iter (Graph.nodes input) (fun v ->
      let { width; height; _ } : node_label = Graph.node input v in
      Graph.set_node g v (Label.node width height);
      match Graph.parent input v with Some parent -> Graph.set_parent g v parent | None -> ());
  Vec.iter (Graph.edges input) (fun e ->
      let { weight; minlen; width; height; labelpos; _ } : edge_label = Graph.label input e in
      Graph.set_edge g e.v e.w e.name (Label.edge weight ?minlen ?width ?height ?labelpos));
  g

let make_space_for_edge_labels (g : layout_graph) =
  let graph = g.label in
  graph.ranksep <- graph.ranksep /. 2.;
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      edge.minlen <- edge.minlen * 2;
      if edge.labelpos <> Center then
        match graph.rankdir with
        | "TB" | "BT" -> edge.width <- edge.width +. edge.labeloffset
        | _ -> edge.height <- edge.height +. edge.labeloffset)

(* A node at the rank of each edge label, so that the rank is not removed as empty. *)
let inject_edge_label_proxies (g : layout_graph) =
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      if edge.width <> 0. && edge.height <> 0. then begin
        let v = Graph.node g e.v and w = Graph.node g e.w in
        let rank = ((w.rank - v.rank) / 2) + v.rank in
        ignore (Util.add_dummy_node g Edge_proxy (Label.node 0. 0. ~rank ~e) "_ep")
      end)

let assign_rank_min_max (g : layout_graph) =
  Vec.iter (Graph.nodes g) (fun v ->
      if Option.is_some (Graph.node g v).border_top then Util.out_of_scope "clusters");
  g.label.max_rank <- 0

let remove_edge_label_proxies (g : layout_graph) =
  Vec.iter (Graph.nodes g) (fun v ->
      match Graph.node g v with
      | { dummy = Edge_proxy; e = Some e; rank; _ } ->
        (Graph.label g e).label_rank <- Some rank;
        Graph.remove_node g v
      | _ -> ())

(* parent-dummy-chains.ts. The walk only finds clusters to put the dummies in; a flat graph has
   none, so every path is empty. *)
type interval = { low : int; lim : int }

let parent_dummy_chains (g : layout_graph) =
  let postorder = String_map.create () in
  let lim = ref 0 in
  let rec number v =
    let low = !lim in
    Vec.iter (Graph.children g v) (fun child -> number child);
    String_map.set postorder v { low; lim = !lim };
    incr lim
  in
  Vec.iter (Graph.children g Graph.root) (fun v -> number v);
  let find_path v w =
    let v_numbers = String_map.find postorder v and w_numbers = String_map.find postorder w in
    let low = if v_numbers.low < w_numbers.low then v_numbers.low else w_numbers.low in
    let lim = if v_numbers.lim > w_numbers.lim then v_numbers.lim else w_numbers.lim in
    let v_path = Vec.create () and w_path = Vec.create () in
    let rec climb v =
      let parent = Graph.parent g v in
      Vec.push v_path parent;
      match parent with
      | Some p ->
        let numbers = String_map.find postorder p in
        if numbers.low > low || lim > numbers.lim then climb p else parent
      | None -> None
    in
    let common = climb v in
    let rec descend w =
      let parent = Graph.parent g w in
      if not (Option.equal String.equal parent common) then begin
        Vec.push w_path parent;
        Option.iter descend parent
      end
    in
    descend w;
    Vec.reverse w_path;
    Vec.concat v_path w_path
  in
  Vec.iter g.label.dummy_chains (fun first ->
      let { v; w; _ } : Graph.edge = Option.get (Graph.node g first).edge_obj in
      let path = find_path v w in
      let current = ref first in
      while not (String.equal !current w) do
        let node = Graph.node g !current in
        Vec.iter path (fun parent ->
            if Option.is_some parent && node.rank <> no_rank then Util.out_of_scope "clusters");
        current := Vec.get (Graph.successors g !current) 0
      done)

let add_border_segments (g : layout_graph) =
  let rec visit v =
    let children = Graph.children g v in
    let node = Graph.node g v in
    Vec.iter children (fun child -> visit child);
    if Option.is_some node.min_rank then Util.out_of_scope "clusters"
  in
  Vec.iter (Graph.children g Graph.root) (fun v -> visit v)

let remove_self_edges (g : layout_graph) =
  Vec.iter (Graph.edges g) (fun e ->
      if String.equal e.v e.w then begin
        let node = Graph.node g e.v in
        let self_edges =
          match node.self_edges with
          | Some self_edges -> self_edges
          | None ->
            let self_edges = Vec.create () in
            node.self_edges <- Some self_edges;
            self_edges
        in
        Vec.push self_edges { self = e; label = Graph.label g e };
        Graph.remove_edge g e
      end)

let has_seven_points (label : edge) =
  match label.points with Some points -> Vec.length points = 7 | None -> false

(* The points of a self edge around (x, y). *)
let self_edge_points x y dx dy : point Vec.t =
  Vec.of_array
    [|
      { x = x +. dx; y = y -. dy };
      { x = x +. dx; y = y -. dy };
      { x; y };
      { x = x -. dx; y = y +. dy };
      { x = x -. dx; y = y +. dy };
      { x; y };
      { x; y };
    |]

let insert_self_edges (g : layout_graph) =
  Vec.iter (Util.build_layer_matrix g) (fun layer ->
      let order_shift = ref 0 in
      Vec.iteri layer (fun v i ->
          let node = Graph.node g v in
          if node.rank = no_rank then node.rank <- 0;
          node.order <- i + !order_shift;
          begin match node.self_edges with
          | Some self_edges ->
            Vec.iter self_edges (fun { self; label } ->
                incr order_shift;
                let dummy =
                  Label.node label.width label.height ~rank:node.rank ~order:(i + !order_shift)
                    ~e:self ~edge_label:label
                in
                ignore (Util.add_dummy_node g Self_edge dummy "_se");
                if not (has_seven_points label) then
                  label.points <- Some (self_edge_points 0. 0. 0. 10.))
          | None -> ()
          end;
          node.self_edges <- None))

let position_self_edges (g : layout_graph) =
  let valid x default = if Float.is_finite x then x else default in
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      match node with
      | { dummy = Self_edge; e = Some e; edge_label = Some label; _ } ->
        let self_node = Graph.node g e.v in
        let x = valid node.x (valid self_node.x 0.) in
        let y = valid node.y (valid self_node.y 0.) in
        let dx = valid self_node.width 0. /. 2. in
        let dy = valid self_node.height 0. /. 2. in
        label.points <- Some (self_edge_points x y dx dy);
        label.x <- Some x;
        label.y <- Some y;
        Graph.set_edge g e.v e.w e.name label;
        Graph.remove_node g v
      | { self_edges = Some self_edges; _ } ->
        Vec.iter self_edges (fun { label; _ } ->
            if not (has_seven_points label) then begin
              let dx = valid node.width 0. /. 2. and dy = valid node.height 0. /. 2. in
              label.points <-
                Some (self_edge_points (valid node.x 0.) (valid node.y 0.) dx dy)
            end)
      | _ -> ())

(* The deep copy that a later dynamic layout would read ([JSON.parse(JSON.stringify(nodes))]). *)
let snapshot (g : layout_graph) =
  let copy_edge_obj ({ v; w; name } : Graph.edge) : Graph.edge = { v; w; name } in
  let copy_point ({ x; y } : point) : point = { x; y } in
  let copy_edge (edge : edge) =
    {
      edge with
      points = Option.map (fun points -> Vec.map points (fun p -> copy_point p)) edge.points;
    }
  in
  let copy_self_edge { self; label } = { self = copy_edge_obj self; label = copy_edge label } in
  let raw_nodes = String_map.create () in
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      String_map.set raw_nodes v
        {
          node with
          edge_label = Option.map copy_edge node.edge_label;
          edge_obj = Option.map copy_edge_obj node.edge_obj;
          e = Option.map copy_edge_obj node.e;
          self_edges =
            Option.map (fun list -> Vec.map list (fun s -> copy_self_edge s)) node.self_edges;
        });
  raw_nodes

let remove_border_nodes (g : layout_graph) =
  Vec.iter (Graph.nodes g) (fun v ->
      if not (Vec.is_empty (Graph.children g v)) then Util.out_of_scope "clusters");
  Vec.iter (Graph.nodes g) (fun v ->
      if (Graph.node g v).dummy = Border then Graph.remove_node g v)

let fixup_edge_label_coords (g : layout_graph) =
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      match edge.x with
      | Some x -> (
        match edge.labelpos with
        | Left ->
          edge.width <- edge.width -. edge.labeloffset;
          edge.x <- Some (x -. ((edge.width /. 2.) +. edge.labeloffset))
        | Right ->
          edge.width <- edge.width -. edge.labeloffset;
          edge.x <- Some (x +. ((edge.width /. 2.) +. edge.labeloffset))
        | Center -> ())
      | None -> ())

(* Moves the drawing to the margins and measures it. *)
let translate_graph (g : layout_graph) =
  let min_x = ref infinity and max_x = ref 0. in
  let min_y = ref infinity and max_y = ref 0. in
  let extend x y width height =
    min_x := Prim.min !min_x (x -. (width /. 2.));
    max_x := Prim.max !max_x (x +. (width /. 2.));
    min_y := Prim.min !min_y (y -. (height /. 2.));
    max_y := Prim.max !max_y (y +. (height /. 2.))
  in
  let graph = g.label in
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      extend node.x node.y node.width node.height);
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      match (edge.x, edge.y) with
      | Some x, Some y -> extend x y edge.width edge.height
      | _ -> ());
  let min_x = !min_x -. graph.marginx and min_y = !min_y -. graph.marginy in
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      node.x <- node.x -. min_x;
      node.y <- node.y -. min_y);
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      Vec.iter (Option.get edge.points) (fun (p : point) ->
          p.x <- p.x -. min_x;
          p.y <- p.y -. min_y);
      begin match edge.x with Some x -> edge.x <- Some (x -. min_x) | None -> ()
      end;
      match edge.y with Some y -> edge.y <- Some (y -. min_y) | None -> ());
  graph.layout_width <- !max_x -. min_x +. graph.marginx;
  graph.layout_height <- !max_y -. min_y +. graph.marginy

let assign_node_intersects (g : layout_graph) =
  Vec.iter (Graph.edges g) (fun e ->
      if not (String.equal e.v e.w) then begin
        let edge = Graph.label g e in
        let node_v = Graph.node g e.v and node_w = Graph.node g e.w in
        let points, first, last =
          match edge.points with
          | Some points -> (points, Vec.get points 0, Vec.last points)
          | None ->
            let points = Vec.create () in
            edge.points <- Some points;
            (points, { x = node_w.x; y = node_w.y }, { x = node_v.x; y = node_v.y })
        in
        Vec.unshift points (Util.intersect_rect node_v first);
        Vec.push points (Util.intersect_rect node_w last)
      end)

let reverse_points_for_reversed_edges (g : layout_graph) =
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      if edge.reversed then Vec.reverse (Option.get edge.points))

let run_layout (g : layout_graph) { core_path; constraints } : result =
  make_space_for_edge_labels g;
  remove_self_edges g;
  Acyclic.run g;
  Nesting_graph.run g;
  Rank.network_simplex (Util.as_non_compound_graph g);
  inject_edge_label_proxies g;
  Util.remove_empty_ranks g;
  Nesting_graph.cleanup g;
  Util.normalize_ranks g;
  assign_rank_min_max g;
  remove_edge_label_proxies g;
  Normalize.run g;
  parent_dummy_chains g;
  add_border_segments g;
  Order.run g constraints None;
  insert_self_edges g;
  Coordinate_system.adjust g;
  Position.run g core_path;
  position_self_edges g;
  let raw_nodes = snapshot g in
  remove_border_nodes g;
  Normalize.undo g;
  fixup_edge_label_coords g;
  Coordinate_system.undo g;
  translate_graph g;
  assign_node_intersects g;
  reverse_points_for_reversed_edges g;
  Acyclic.undo g;
  { graph = g; raw_nodes }

let update_input_graph (input : input_graph) (g : layout_graph) =
  Vec.iter (Graph.nodes input) (fun v ->
      let label = Graph.node input v in
      let node = Graph.node g v in
      label.x <- node.x;
      label.y <- node.y;
      label.order <- node.order;
      label.rank <- node.rank;
      if not (Vec.is_empty (Graph.children g v)) then Util.out_of_scope "clusters");
  Vec.iter (Graph.edges input) (fun e ->
      let label = Graph.label input e in
      let edge = Graph.label g e in
      label.points <- edge.points;
      if Option.is_some edge.x then begin
        label.x <- edge.x;
        label.y <- edge.y
      end);
  input.label.width <- g.label.layout_width;
  input.label.height <- g.label.layout_height

(* [recursiveClusterLayout] without clusters: no edge is set aside. *)
let layout (input : input_graph) options =
  let clusters =
    Vec.filter (Graph.nodes input) (fun v -> not (Vec.is_empty (Graph.children input v)))
  in
  if not (Vec.is_empty clusters) then Util.out_of_scope "clusters";
  let isolated = String_set.create () in
  Vec.iter (Graph.edges input) (fun e ->
      if String_set.mem isolated e.v || String_set.mem isolated e.w then
        Util.out_of_scope "clusters");
  let g = build_layout_graph input in
  input.label.previous <- Some (run_layout g options);
  update_input_graph input g
