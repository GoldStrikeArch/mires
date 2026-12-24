(* position/: the y coordinates (index.ts) and the x coordinates after Brandes and Koepf (bk.ts).

   [root], [align], [pos] and the coordinates of an alignment are maps from node ids. *)

open Label

type conflicts = unit String_map.t String_map.t

(* Conflicts *)

let add_conflict (conflicts : conflicts) v w =
  let add v w =
    let conflicts_v =
      match String_map.find_opt conflicts v with
      | Some conflicts_v -> conflicts_v
      | None ->
        let conflicts_v = String_map.create () in
        String_map.set conflicts v conflicts_v;
        conflicts_v
    in
    String_map.set conflicts_v w ()
  in
  if (v : string) > w then add w v else add v w

let has_conflict (conflicts : conflicts) v w =
  let has v w =
    match String_map.find_opt conflicts v with
    | Some conflicts_v -> String_map.mem conflicts_v w
    | None -> false
  in
  if (v : string) > w then has w v else has v w

let find_other_inner_segment_node (g : layout_graph) v =
  if (Graph.node g v).dummy <> Not_dummy then
    Vec.find (Graph.predecessors g v) (fun u -> (Graph.node g u).dummy <> Not_dummy)
  else None

(* Non-inner segments that cross an inner segment, which joins two dummies. *)
let find_type1_conflicts (g : layout_graph) layering : conflicts =
  let conflicts = String_map.create () in
  let visit_layer previous layer =
    let k0 = ref 0 and scan_pos = ref 0 in
    let previous_length = Vec.length previous in
    let last_node = Vec.last layer in
    Vec.iteri layer (fun v i ->
        let w = find_other_inner_segment_node g v in
        let k1 = match w with Some w -> (Graph.node g w).order | None -> previous_length in
        if Option.is_some w || String.equal v last_node then begin
          Vec.iter
            (Vec.slice layer !scan_pos (i + 1))
            (fun scan_node ->
              Vec.iter (Graph.predecessors g scan_node) (fun u ->
                  let u_label = Graph.node g u in
                  let u_pos = u_label.order in
                  if
                    (u_pos < !k0 || k1 < u_pos)
                    && not
                         (u_label.dummy <> Not_dummy
                         && (Graph.node g scan_node).dummy <> Not_dummy)
                  then add_conflict conflicts u scan_node));
          scan_pos := i + 1;
          k0 := k1
        end)
  in
  for i = 1 to Vec.length layering - 1 do
    visit_layer (Vec.get layering (i - 1)) (Vec.get layering i)
  done;
  conflicts

(* Crossings of inner segments at the borders of clusters. *)
let find_type2_conflicts (g : layout_graph) : conflicts =
  if Vec.find_index (Graph.nodes g) (fun v -> (Graph.node g v).dummy = Border) >= 0 then
    Util.out_of_scope "clusters";
  String_map.create ()

(* Alignment *)

let is_in_core_path v (g : layout_graph) core_path =
  match core_path with
  | None -> false
  | Some core_path -> (
    match Graph.node g v with
    | { edge_obj = Some e; edge_label = Some label; _ } when not label.reversed ->
      let source = Vec.index_of core_path e.v and target = Vec.index_of core_path e.w in
      let length = Vec.length core_path in
      (source <> -1 && target <> -1 && source = (target + 1) mod length)
      || source = (target - 1) mod length
    | _ -> false)

let core_path_includes core_path v =
  match core_path with None -> false | Some core_path -> Vec.index_of core_path v >= 0

type alignment = { root : string String_map.t; align : string String_map.t }

let vertical_alignment (g : layout_graph) layering conflicts neighbors_of core_path =
  let root = String_map.create () in
  let align = String_map.create () in
  let pos = String_map.create () in
  Vec.iter layering (fun layer ->
      Vec.iteri layer (fun v order ->
          String_map.set root v v;
          String_map.set align v v;
          String_map.set pos v order));
  Vec.iter layering (fun layer ->
      let previous_index = ref (-1) in
      let already_aligned_index = ref (-1) in
      let has_shifted = ref false in
      let core_node_index =
        Vec.find_index layer (fun v ->
            core_path_includes core_path v || is_in_core_path v g core_path)
      in
      let layer =
        if core_node_index > 0 then begin
          let core_node = Vec.get layer core_node_index in
          let shifted = Vec.copy layer in
          Vec.remove shifted core_node_index;
          Vec.unshift shifted core_node;
          has_shifted := true;
          shifted
        end
        else layer
      in
      Vec.iter layer (fun v ->
          let ws = neighbors_of g v in
          if not (Vec.is_empty ws) then begin
            let ws =
              if core_path_includes core_path v then
                Vec.filter ws (fun w -> is_in_core_path w g core_path)
              else ws
            in
            Vec.sort ws (fun a b -> String_map.find_or pos a 0 - String_map.find_or pos b 0);
            let count = Vec.length ws in
            (* The one or two medians. *)
            for i = (count - 1) / 2 to count / 2 do
              if i < count then begin
                let w = Vec.get ws i in
                let pos_w = String_map.find pos w in
                if
                  String.equal (String_map.find align v) v
                  && !previous_index < pos_w
                  && pos_w <> !already_aligned_index
                  && not (has_conflict conflicts v w)
                then begin
                  let root_w = String_map.find root w in
                  String_map.set align w v;
                  String_map.set root v root_w;
                  String_map.set align v root_w;
                  previous_index := pos_w;
                  if !has_shifted then begin
                    previous_index := -1;
                    already_aligned_index := pos_w;
                    has_shifted := false
                  end
                end
              end
            done
          end));
  { root; align }

(* Compaction *)

(* The least distance between the centres of [v] and its left neighbour [w]. *)
let separation (g : layout_graph) reverse_sep v w =
  let { nodesep; edgesep; _ } = g.label in
  let v_label = Graph.node g v and w_label = Graph.node g w in
  let gap (node : node) = (if node.dummy <> Not_dummy then edgesep else nodesep) /. 2. in
  let shift sum delta =
    if delta <> 0. then sum +. if reverse_sep then delta else -.delta else sum
  in
  let sum = v_label.width /. 2. in
  let sum =
    match v_label.labelpos with
    | Some Left -> shift sum (-.v_label.width /. 2.)
    | Some Right -> shift sum (v_label.width /. 2.)
    | _ -> sum
  in
  let sum = sum +. gap v_label in
  let sum = sum +. gap w_label in
  let sum = sum +. (w_label.width /. 2.) in
  match w_label.labelpos with
  | Some Left -> shift sum (w_label.width /. 2.)
  | Some Right -> shift sum (-.w_label.width /. 2.)
  | _ -> sum

type block_graph = (unit, unit, float) Graph.t

let build_block_graph (g : layout_graph) layering root reverse_sep : block_graph =
  let blocks = Graph.create ~default_node_label:(fun _ -> ()) () in
  Vec.iter layering (fun layer ->
      let previous = ref None in
      Vec.iter layer (fun v ->
          let v_root = String_map.find root v in
          Graph.ensure_node blocks v_root;
          begin match !previous with
          | Some u ->
            let u_root = String_map.find root u in
            let previous_max = Graph.edge_or blocks u_root v_root 0. in
            Graph.set_edge blocks u_root v_root None
              (Prim.max (separation g reverse_sep v u) previous_max)
          | None -> ()
          end;
          previous := Some v));
  blocks

let horizontal_compaction (g : layout_graph) layering { root; align } reverse_sep =
  let xs = String_map.create () in
  let blocks = build_block_graph g layering root reverse_sep in
  let border_type = if reverse_sep then Left else Right in
  let iterate set_x next_nodes =
    let stack = Vec.copy (Graph.nodes blocks) in
    let visited = String_set.create () in
    while not (Vec.is_empty stack) do
      let v = Vec.pop stack in
      if String_set.mem visited v then set_x v
      else begin
        String_set.add visited v;
        Vec.push stack v;
        Vec.iter (next_nodes blocks v) (fun w -> Vec.push stack w)
      end
    done
  in
  (* The least coordinates, from left to right. *)
  let pass1 v =
    let edges = Graph.in_edges blocks v in
    let x = ref 0. in
    for i = 0 to Vec.length edges - 1 do
      let e = Vec.get edges i in
      x := Prim.max !x (String_map.find_or xs e.v 0. +. Graph.label blocks e)
    done;
    String_map.set xs v !x
  in
  (* Then blocks move right as far as their neighbours let them. *)
  let pass2 v =
    let edges = Graph.out_edges blocks v in
    let least = ref infinity in
    for i = 0 to Vec.length edges - 1 do
      let e = Vec.get edges i in
      least := Prim.min !least (String_map.find_or xs e.w 0. -. Graph.label blocks e)
    done;
    let at_border =
      match (Graph.node g v).border_type with Some side -> side = border_type | None -> false
    in
    if !least <> infinity && not at_border then
      String_map.set xs v (Prim.max (String_map.find_or xs v 0.) !least)
  in
  iterate pass1 Graph.predecessors;
  iterate pass2 Graph.successors;
  Vec.iter (String_map.keys align) (fun v ->
      String_map.set xs v (String_map.find_or xs (String_map.find root v) 0.));
  xs

(* Combining the four alignments, which are in the order ul, ur, dl, dr *)

let find_smallest_width_alignment (g : layout_graph) xss =
  let least = ref infinity and found = ref (Vec.get xss 0) in
  Vec.iter xss (fun xs ->
      let max = ref neg_infinity and min = ref infinity in
      String_map.iter xs (fun x v ->
          let half_width = (Graph.node g v).width /. 2. in
          max := Prim.max (x +. half_width) !max;
          min := Prim.min (x -. half_width) !min);
      let width = !max -. !min in
      if width < !least then begin
        least := width;
        found := xs
      end);
  !found

let least xs =
  let least = ref infinity in
  Vec.iter (String_map.values xs) (fun x -> least := Prim.min !least x);
  !least

let greatest xs =
  let greatest = ref neg_infinity in
  Vec.iter (String_map.values xs) (fun x -> greatest := Prim.max !greatest x);
  !greatest

let align_coordinates xss align_to =
  let align_to_min = least align_to and align_to_max = greatest align_to in
  for i = 0 to 3 do
    let xs = Vec.get xss i in
    if xs != align_to then begin
      let delta =
        if i land 1 = 0 then align_to_min -. least xs else align_to_max -. greatest xs
      in
      if delta <> 0. then Vec.set xss i (String_map.map xs (fun x -> x +. delta))
    end
  done

let alignment_index name =
  match Prim.lowercase name with
  | "ul" -> 0
  | "ur" -> 1
  | "dl" -> 2
  | "dr" -> 3
  | _ -> -1

let balance xss align =
  let result = String_map.create () in
  String_map.iter (Vec.get xss 0) (fun _ v ->
      let chosen = match align with Some name -> alignment_index name | None -> -1 in
      let x =
        if chosen >= 0 then String_map.find (Vec.get xss chosen) v
        else begin
          let xs = Vec.map xss (fun xs -> String_map.find_or xs v 0.) in
          Vec.sort xs (fun (a : float) b -> if a < b then -1 else if a > b then 1 else 0);
          (Vec.get xs 1 +. Vec.get xs 2) /. 2.
        end
      in
      String_map.set result v x);
  result

let position_x (g : layout_graph) core_path =
  let layering = Util.build_layer_matrix g in
  let conflicts = find_type1_conflicts g layering in
  String_map.iter (find_type2_conflicts g) (fun conflicts_v v ->
      String_map.set conflicts v conflicts_v);
  let xss = Vec.create () in
  let align layering neighbors_of right =
    let alignment = vertical_alignment g layering conflicts neighbors_of core_path in
    let xs = horizontal_compaction g layering alignment right in
    Vec.push xss (if right then String_map.map xs (fun x -> -.x) else xs)
  in
  let align_both layering neighbors_of =
    align layering neighbors_of false;
    align (Vec.map layering (fun layer -> Vec.rev_copy layer)) neighbors_of true
  in
  align_both layering Graph.predecessors;
  align_both (Vec.rev_copy layering) Graph.successors;
  align_coordinates xss (find_smallest_width_alignment g xss);
  balance xss g.label.align

let position_y (g : layout_graph) =
  let layering = Util.build_layer_matrix g in
  let { ranksep; rankalign; _ } = g.label in
  let previous_y = ref 0. in
  Vec.iter layering (fun layer ->
      let max_height = ref 0. in
      Vec.iter layer (fun v ->
          let { height; _ } : node = Graph.node g v in
          if not (!max_height > height) then max_height := height);
      let max_height = !max_height in
      Vec.iter layer (fun v ->
          let node = Graph.node g v in
          node.y <-
            (match rankalign with
            | Top -> !previous_y +. (node.height /. 2.)
            | Bottom -> !previous_y +. max_height -. (node.height /. 2.)
            | Middle -> !previous_y +. (max_height /. 2.)));
      previous_y := !previous_y +. (max_height +. ranksep))

let run (g : layout_graph) core_path =
  let g = Util.as_non_compound_graph g in
  position_y g;
  String_map.iter (position_x g core_path) (fun x v -> (Graph.node g v).x <- x)
