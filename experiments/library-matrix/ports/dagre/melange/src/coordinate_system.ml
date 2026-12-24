(* coordinate-system.ts: the layout runs top to bottom; other directions swap or mirror. *)

open Label

let swap_width_height (g : layout_graph) =
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      let width = node.width in
      node.width <- node.height;
      node.height <- width);
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      let width = edge.width in
      edge.width <- edge.height;
      edge.height <- width)

let reverse_y (g : layout_graph) =
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      node.y <- -.node.y);
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      Option.iter
        (fun points -> Vec.iter points (fun (p : point) -> p.y <- -.p.y))
        edge.points;
      match edge.y with Some y -> edge.y <- Some (-.y) | None -> ())

let swap_xy (g : layout_graph) =
  Vec.iter (Graph.nodes g) (fun v ->
      let node = Graph.node g v in
      let x = node.x in
      node.x <- node.y;
      node.y <- x);
  Vec.iter (Graph.edges g) (fun e ->
      let edge = Graph.label g e in
      Option.iter
        (fun points ->
          Vec.iter points (fun (p : point) ->
              let x = p.x in
              p.x <- p.y;
              p.y <- x))
        edge.points;
      if Option.is_some edge.x then begin
        let x = edge.x in
        edge.x <- edge.y;
        edge.y <- x
      end)

let adjust (g : layout_graph) =
  match Prim.lowercase g.label.rankdir with
  | "lr" | "rl" -> swap_width_height g
  | _ -> ()

let undo (g : layout_graph) =
  let rankdir = Prim.lowercase g.label.rankdir in
  begin match rankdir with "bt" | "rl" -> reverse_y g | _ -> ()
  end;
  match rankdir with
  | "lr" | "rl" ->
    swap_xy g;
    swap_width_height g
  | _ -> ()
