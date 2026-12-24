(* The seeded program of libraries/dagre/reference.mjs. [Host] reads the input and builds the
   result. *)

open Layout

(* [int] arithmetic wraps to 32 bits, as [| 0] and [Math.imul] do. *)
let mulberry32 seed =
  let state = ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = (s lxor (s lsr 15)) * (1 lor s) in
    let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

(* The value may be fractional; the sum is truncated to 32 bits. *)
let mix h value = int_of_float (float_of_int (h * 31) +. value)
let mix_int h value = (h * 31) + value

(* [Math.floor(random() * n)]; the product is not negative. *)
let below random n = int_of_float (random () *. float_of_int n)

let build input seed : input_graph =
  let shape = mulberry32 seed in
  let int n = below shape n in
  let size = mulberry32 (seed + Host.salt input) in
  let count = Host.nodes input in
  let graph =
    Graph.create ~multigraph:true ~default_node_label:Graph.no_default
      {
        rankdir = Host.rankdir input;
        nodesep = Host.nodesep input;
        ranksep = Host.ranksep input;
        marginx = 8.;
        marginy = 8.;
        width = 0.;
        height = 0.;
        previous = None;
      }
  in
  let name i = "n" ^ string_of_int i in
  for i = 0 to count - 1 do
    let width = float_of_int (40 + below size 160) in
    let height = float_of_int (24 + below size 40) in
    Graph.set_node graph (name i) { width; height; x = 0.; y = 0.; rank = 0; order = 0 }
  done;
  let labels = Host.labels input in
  let label () =
    if int 100 < labels then begin
      let width = float_of_int (20 + below size 60) in
      let minlen = 1 + int 2 in
      let weight = 1 + int 3 in
      let labelpos = match int 3 with 0 -> Label.Left | 1 -> Center | _ -> Right in
      {
        weight;
        minlen = Some minlen;
        width = Some width;
        height = Some 14.;
        labelpos = Some labelpos;
        points = None;
        x = None;
        y = None;
      }
    end
    else begin
      let weight = 1 + int 2 in
      {
        weight;
        minlen = None;
        width = None;
        height = None;
        labelpos = None;
        points = None;
        x = None;
        y = None;
      }
    end
  in
  let window = Host.window input and dense = Host.dense input in
  for i = 1 to count - 1 do
    let parents = if int 100 < dense then 2 else 1 in
    for k = 0 to parents - 1 do
      let parent = i - 1 - int window in
      let parent = if parent < 0 then 0 else parent in
      Graph.set_edge graph (name parent) (name i) (Some ("e" ^ string_of_int k)) (label ())
    done;
    let odd = int 100 in
    if odd < 3 then begin
      let target = int i in
      Graph.set_edge graph (name i) (name target) (Some "back") (label ())
    end
    else if odd < 5 then Graph.set_edge graph (name i) (name i) (Some "self") (label ())
  done;
  graph

let run_graph input index =
  let detail = Host.detail input in
  let graph = build input (Host.seed input + index) in
  layout graph { core_path = None; constraints = Vec.create () };
  let hash = ref 0 and points = ref 0 in
  let sum_x = ref 0. and sum_y = ref 0. in
  let nodes = Vec.create () in
  Vec.iter (Graph.nodes graph) (fun v ->
      let { x; y; rank; order; _ } : node_label = Graph.node graph v in
      hash := mix_int (mix_int (mix (mix !hash (x *. 64.)) (y *. 64.)) rank) order;
      if detail then
        Vec.push nodes
          (Host.row
             (Vec.of_array
                [| Host.string v; Host.float x; Host.float y; Host.int rank; Host.int order |])));
  let edges = Vec.create () in
  Vec.iter (Graph.edges graph) (fun e ->
      let edge = Graph.label graph e in
      let edge_points = Option.get edge.points in
      points := !points + Vec.length edge_points;
      Vec.iter edge_points (fun { x; y } ->
          sum_x := !sum_x +. x;
          sum_y := !sum_y +. y;
          hash := mix (mix !hash (x *. 64.)) (y *. 64.));
      if detail then begin
        let pair x y = Host.row (Vec.of_array [| Host.float x; Host.float y |]) in
        let label =
          match (edge.x, edge.y) with
          | Some x, Some y -> pair x y
          | _ -> Host.row (Vec.create ())
        in
        Vec.push edges
          (Host.row
             (Vec.of_array
                [|
                  Host.string e.v;
                  Host.string e.w;
                  Host.string (Option.value e.name ~default:"");
                  label;
                  Host.row (Vec.map edge_points (fun { x; y } -> pair x y));
                |]))
      end);
  let result =
    Vec.of_array
      [|
        Host.int graph.node_count;
        Host.int graph.edge_count;
        Host.int !points;
        Host.float graph.label.width;
        Host.float graph.label.height;
        Host.float !sum_x;
        Host.float !sum_y;
        Host.int !hash;
      |]
  in
  if detail then begin
    Vec.push result (Host.row nodes);
    Vec.push result (Host.row edges)
  end;
  Host.row result

let run input =
  Util.id_counter := 0;
  Host.row (Vec.init (Host.graphs input) (fun index -> run_graph input index))
