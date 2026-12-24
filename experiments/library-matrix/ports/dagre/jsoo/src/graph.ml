(* The [Graph] of @dagrejs/graphlib: a directed or undirected multigraph whose nodes and edges are
   keyed by strings. ['g], ['n] and ['e] are the labels of the graph, its nodes and its edges.

   [compound] graphs also keep the parent of each node; [root] stands for "no parent". *)

type edge = { v : string; w : string; name : string option }

type compound = {
  parent : string String_map.t;
  children : unit String_map.t String_map.t;
}

type ('g, 'n, 'e) t = {
  directed : bool;
  multigraph : bool;
  compound : compound option;
  label : 'g;
  default_node_label : string -> 'n;
  nodes : 'n String_map.t;
  ins : edge String_map.t String_map.t;
  preds : int String_map.t String_map.t;
  outs : edge String_map.t String_map.t;
  sucs : int String_map.t String_map.t;
  edge_objs : edge String_map.t;
  edge_labels : 'e String_map.t;
  mutable node_count : int;
  mutable edge_count : int;
}

let root = "\000"

let create ?(directed = true) ?(multigraph = false) ?(compound = false) ~default_node_label label =
  let compound =
    if compound then begin
      let children = String_map.create () in
      String_map.set children root (String_map.create ());
      Some { parent = String_map.create (); children }
    end
    else None
  in
  {
    directed;
    multigraph;
    compound;
    label;
    default_node_label;
    nodes = String_map.create ();
    ins = String_map.create ();
    preds = String_map.create ();
    outs = String_map.create ();
    sucs = String_map.create ();
    edge_objs = String_map.create ();
    edge_labels = String_map.create ();
    node_count = 0;
    edge_count = 0;
  }

(* For graphs whose nodes are always added with a label. *)
let no_default v = invalid_arg ("node without a label: " ^ v)

(* Nodes *)

let nodes g = String_map.keys g.nodes
let has_node g v = String_map.mem g.nodes v

(* The label of a node that the graph has. *)
let node g v = String_map.find g.nodes v

let add_node g v label =
  String_map.set g.nodes v label;
  begin match g.compound with
  | Some { parent; children } ->
    String_map.set parent v root;
    String_map.set children v (String_map.create ());
    String_map.set (String_map.find children root) v ()
  | None -> ()
  end;
  String_map.set g.ins v (String_map.create ());
  String_map.set g.preds v (String_map.create ());
  String_map.set g.outs v (String_map.create ());
  String_map.set g.sucs v (String_map.create ());
  g.node_count <- g.node_count + 1

let set_node g v label =
  if has_node g v then String_map.set g.nodes v label else add_node g v label

(* [setNode] without a label. *)
let ensure_node g v = if not (has_node g v) then add_node g v (g.default_node_label v)

(* Hierarchy *)

let parent g v =
  match g.compound with
  | Some { parent; _ } -> (
    match String_map.find_opt parent v with
    | Some p when not (String.equal p root) -> Some p
    | _ -> None)
  | None -> None

let children g v =
  match g.compound with
  | Some { children; _ } -> (
    match String_map.find_opt children v with
    | Some set -> String_map.keys set
    | None -> Vec.create ())
  | None -> if String.equal v root then nodes g else Vec.create ()

let remove_from_parent { parent; children } v =
  String_map.remove (String_map.find children (String_map.find parent v)) v

let rec check_cycle g v ancestor =
  if String.equal ancestor v then invalid_arg ("cycle at " ^ v);
  match parent g ancestor with Some next -> check_cycle g v next | None -> ()

(* [setParent]; [p] is [root] when the parent is removed. *)
let set_parent g v p =
  match g.compound with
  | None -> invalid_arg "Cannot set parent in a non-compound graph"
  | Some compound ->
    if not (String.equal p root) then begin
      check_cycle g v p;
      ensure_node g p
    end;
    ensure_node g v;
    remove_from_parent compound v;
    String_map.set compound.parent v p;
    String_map.set (String_map.find compound.children p) v ()

(* Edges *)

let join v w name =
  v ^ "\001" ^ w ^ "\001" ^ match name with Some name -> name | None -> "\000"

let edge_id g v w name =
  if (not g.directed) && (v : string) > w then join w v name else join v w name

let edges g = String_map.values g.edge_objs

(* The label of an edge that the graph has. *)
let label g e = String_map.find g.edge_labels (edge_id g e.v e.w e.name)

(* [edge(v, w)] and [hasEdge(v, w)] *)
let edge g v w = String_map.find_opt g.edge_labels (edge_id g v w None)
let edge_or g v w default = String_map.find_or g.edge_labels (edge_id g v w None) default
let has_edge g v w = String_map.mem g.edge_labels (edge_id g v w None)

let increment map key =
  match String_map.find_opt map key with
  | Some count -> String_map.set map key (count + 1)
  | None -> String_map.set map key 1

let decrement map key =
  match String_map.find_opt map key with
  | Some 1 -> String_map.remove map key
  | Some count -> String_map.set map key (count - 1)
  | None -> ()

let set_edge g v w name label =
  let id = edge_id g v w name in
  if String_map.mem g.edge_labels id then String_map.set g.edge_labels id label
  else begin
    if Option.is_some name && not g.multigraph then
      invalid_arg "Cannot set a named edge when isMultigraph = false";
    ensure_node g v;
    ensure_node g w;
    String_map.set g.edge_labels id label;
    let e =
      if (not g.directed) && (v : string) > w then { v = w; w = v; name } else { v; w; name }
    in
    let { v; w; _ } = e in
    String_map.set g.edge_objs id e;
    increment (String_map.find g.preds w) v;
    increment (String_map.find g.sucs v) w;
    String_map.set (String_map.find g.ins w) id e;
    String_map.set (String_map.find g.outs v) id e;
    g.edge_count <- g.edge_count + 1
  end

let remove_edge_by_id g id =
  match String_map.find_opt g.edge_objs id with
  | Some { v; w; _ } ->
    String_map.remove g.edge_labels id;
    String_map.remove g.edge_objs id;
    decrement (String_map.find g.preds w) v;
    decrement (String_map.find g.sucs v) w;
    String_map.remove (String_map.find g.ins w) id;
    String_map.remove (String_map.find g.outs v) id;
    g.edge_count <- g.edge_count - 1
  | None -> ()

let remove_edge g e = remove_edge_by_id g (edge_id g e.v e.w e.name)

let remove_node g v =
  if has_node g v then begin
    let remove id = remove_edge g (String_map.find g.edge_objs id) in
    String_map.remove g.nodes v;
    begin match g.compound with
    | Some compound ->
      remove_from_parent compound v;
      String_map.remove compound.parent v;
      Vec.iter (children g v) (fun child -> set_parent g child root);
      String_map.remove compound.children v
    | None -> ()
    end;
    Vec.iter (String_map.keys (String_map.find g.ins v)) (fun id -> remove id);
    String_map.remove g.ins v;
    String_map.remove g.preds v;
    Vec.iter (String_map.keys (String_map.find g.outs v)) (fun id -> remove id);
    String_map.remove g.outs v;
    String_map.remove g.sucs v;
    g.node_count <- g.node_count - 1
  end

(* Neighbourhood; the node is in the graph. *)

let in_edges g v = String_map.values (String_map.find g.ins v)
let out_edges g v = String_map.values (String_map.find g.outs v)

let node_edges g v =
  let all = String_map.create () in
  let add e id = String_map.set all id e in
  String_map.iter (String_map.find g.ins v) (fun e id -> add e id);
  String_map.iter (String_map.find g.outs v) (fun e id -> add e id);
  String_map.values all

let predecessors g v = String_map.keys (String_map.find g.preds v)
let successors g v = String_map.keys (String_map.find g.sucs v)

let neighbors g v =
  let set = String_set.of_vec (predecessors g v) in
  Vec.iter (successors g v) (fun w -> String_set.add set w);
  String_set.to_vec set

let sources g = Vec.filter (nodes g) (fun v -> Vec.is_empty (in_edges g v))

(* The depth-first walk of alg/reduce: from each root in turn, with an explicit stack. *)

type order = Pre | Post
type frame = { at : string; neighbors : string Vec.t; mutable next : int }

let walk g roots order =
  let result = Vec.create () in
  let visited = String_set.create () in
  let stack = Vec.create () in
  let enter v =
    String_set.add visited v;
    if order = Pre then Vec.push result v;
    let neighbors = if g.directed then successors g v else neighbors g v in
    Vec.push stack { at = v; neighbors; next = 0 }
  in
  Vec.iter roots (fun v ->
      if not (has_node g v) then invalid_arg ("Graph does not have node: " ^ v);
      if not (String_set.mem visited v) then begin
        enter v;
        while not (Vec.is_empty stack) do
          let frame = Vec.last stack in
          if frame.next < Vec.length frame.neighbors then begin
            let w = Vec.get frame.neighbors frame.next in
            frame.next <- frame.next + 1;
            if not (String_set.mem visited w) then enter w
          end
          else begin
            ignore (Vec.pop stack);
            if order = Post then Vec.push result frame.at
          end
        done
      end);
  result

let preorder g roots = walk g roots Pre
let postorder g roots = walk g roots Post
