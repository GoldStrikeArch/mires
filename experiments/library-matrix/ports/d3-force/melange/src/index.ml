(* Entry of the Melange port: the seeded program of libraries/d3-force/reference.mjs. The input is
   read in place through a [Js.t] object type; the result is a JS array of numbers. *)

type input =
  < seed : int
  ; salt : float
  ; nodes : int
  ; links : int
  ; world : float
  ; coincident : int
  ; ticks : int
  ; alphaDecay : float
  ; velocityDecay : float
  ; charge : float
  ; theta : float
  ; distanceMax : float
  ; distance : float
  ; linkIterations : int
  ; radius : float
  ; collideIterations : int
  ; gravity : float
  ; center : bool >
  Js.t

let run (input : input) =
  let next = Random.mulberry32 input##seed in
  let int n = int_of_float (Js.Math.floor_float (next () *. float_of_int n)) in
  let count = input##nodes and coincident = input##coincident in
  let world = input##world and salt = input##salt in
  let nodes = [||] in
  for i = 0 to count - 1 do
    let x = (next () *. world) +. salt in
    let y = (next () *. world) +. salt in
    let node : Quadtree.node =
      if coincident > 0 && i mod coincident = 1 then
        let previous : Quadtree.node = Array.unsafe_get nodes (i - 1) in
        { index = 0; x = previous.x; y = previous.y; vx = nan; vy = nan }
      else { index = 0; x; y; vx = nan; vy = nan }
    in
    ignore (Js.Array.push nodes ~value:node)
  done;
  let links =
    if count > 0 then
      Array.init input##links (fun _ ->
          let source_id = int count in
          let target_id = int count in
          { Forces.source_id; target_id })
    else [||]
  in

  let simulation =
    Simulation.make nodes ~alpha_decay:input##alphaDecay
      ~velocity_decay:input##velocityDecay
  in
  let distance_max = input##distanceMax in
  let distance_max = if distance_max > 0. then Some distance_max else None in
  Simulation.force simulation "charge"
    (Forces.many_body ?distance_max ~strength:input##charge ~theta:input##theta ());
  if input##links > 0 then
    Simulation.force simulation "link"
      (Forces.link links ~distance:input##distance ~iterations:input##linkIterations);
  if input##radius > 0. then
    Simulation.force simulation "collide"
      (Forces.collide ~radius:input##radius ~iterations:input##collideIterations);
  let gravity = input##gravity in
  if gravity > 0. then begin
    Simulation.force simulation "x" (Forces.x salt ~strength:gravity);
    Simulation.force simulation "y" (Forces.y salt ~strength:gravity)
  end;
  if input##center then Simulation.force simulation "center" (Forces.center salt salt);
  Simulation.tick simulation input##ticks;

  let out = [| simulation.alpha |] in
  Array.iter
    (fun { Quadtree.x; y; vx; vy; _ } ->
      ignore (Js.Array.pushMany out ~values:[| x; y; vx; vy |]))
    nodes;
  out
