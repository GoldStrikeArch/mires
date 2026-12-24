(* acyclic.ts: reverses the edges that close a cycle in a depth-first walk. *)

open Label

let dfs_fas (g : layout_graph) =
  let fas = Vec.create () in
  let stack = String_set.create () in
  let visited = String_set.create () in
  let rec dfs v =
    if not (String_set.mem visited v) then begin
      String_set.add visited v;
      String_set.add stack v;
      let out = Graph.out_edges g v in
      for i = 0 to Vec.length out - 1 do
        let e = Vec.get out i in
        if String_set.mem stack e.Graph.w then Vec.push fas e else dfs e.w
      done;
      String_set.remove stack v
    end
  in
  Vec.iter (Graph.sources g) (fun v -> dfs v);
  Vec.iter (Graph.nodes g) (fun v -> dfs v);
  fas

let run (g : layout_graph) =
  Vec.iter (dfs_fas g) (fun e ->
      let label = Graph.label g e in
      Graph.remove_edge g e;
      label.forward_name <- e.name;
      label.reversed <- true;
      Graph.set_edge g e.w e.v (Some (Util.unique_id "rev")) label)

let undo (g : layout_graph) =
  Vec.iter (Graph.edges g) (fun e ->
      let label = Graph.label g e in
      if label.reversed then begin
        Graph.remove_edge g e;
        let forward_name = label.forward_name in
        label.reversed <- false;
        label.forward_name <- None;
        Graph.set_edge g e.w e.v forward_name label
      end)
