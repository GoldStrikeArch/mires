(* normalize.ts: splits long edges into chains of dummy nodes between adjacent ranks. *)

open Label

let normalize_edge (g : layout_graph) (e : Graph.edge) =
  let v_rank = (Graph.node g e.v).rank in
  let w_rank = (Graph.node g e.w).rank in
  let label = Graph.label g e in
  if w_rank <> v_rank + 1 then begin
    Graph.remove_edge g e;
    let v = ref e.v in
    for rank = v_rank + 1 to w_rank - 1 do
      label.points <- Some (Vec.create ());
      let attrs = Label.node 0. 0. ~edge_label:label ~edge_obj:e ~rank in
      let dummy = Util.add_dummy_node g Edge attrs "_d" in
      begin match label.label_rank with
      | Some label_rank when label_rank = rank ->
        attrs.width <- label.width;
        attrs.height <- label.height;
        attrs.dummy <- Edge_label;
        attrs.labelpos <- Some label.labelpos
      | _ -> ()
      end;
      Graph.set_edge g !v dummy e.name (Label.edge label.weight);
      if rank = v_rank + 1 then Vec.push g.label.dummy_chains dummy;
      v := dummy
    done;
    Graph.set_edge g !v e.w e.name (Label.edge label.weight)
  end

let run (g : layout_graph) =
  g.label.dummy_chains <- Vec.create ();
  Vec.iter (Graph.edges g) (fun e -> normalize_edge g e)

(* Turns the chains back into edges, whose points are the places of the dummies. *)
let undo (g : layout_graph) =
  Vec.iter g.label.dummy_chains (fun first ->
      let node = Graph.node g first in
      let label = Option.get node.edge_label in
      let e = Option.get node.edge_obj in
      Graph.set_edge g e.v e.w e.name label;
      let points = Option.get label.points in
      let rec unlink v (node : node) =
        if node.dummy <> Not_dummy then begin
          let w = Vec.get (Graph.successors g v) 0 in
          Graph.remove_node g v;
          Vec.push points { x = node.x; y = node.y };
          if node.dummy = Edge_label then begin
            label.x <- Some node.x;
            label.y <- Some node.y;
            label.width <- node.width;
            label.height <- node.height
          end;
          unlink w (Graph.node g w)
        end
      in
      unlink first node)
