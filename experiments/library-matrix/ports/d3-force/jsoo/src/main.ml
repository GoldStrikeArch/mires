(* Entry of the js_of_ocaml port: the seeded program of libraries/d3-force/reference.mjs. The input
   is read in place through a class type; the result is a JS array of numbers. *)

open Js_of_ocaml

class type input = object
  method seed : int Js.readonly_prop
  method salt : Js.number Js.t Js.readonly_prop
  method nodes : int Js.readonly_prop
  method links : int Js.readonly_prop
  method world : Js.number Js.t Js.readonly_prop
  method coincident : int Js.readonly_prop
  method ticks : int Js.readonly_prop
  method alphaDecay : Js.number Js.t Js.readonly_prop
  method velocityDecay : Js.number Js.t Js.readonly_prop
  method charge : Js.number Js.t Js.readonly_prop
  method theta : Js.number Js.t Js.readonly_prop
  method distanceMax : Js.number Js.t Js.readonly_prop
  method distance : Js.number Js.t Js.readonly_prop
  method linkIterations : int Js.readonly_prop
  method radius : Js.number Js.t Js.readonly_prop
  method collideIterations : int Js.readonly_prop
  method gravity : Js.number Js.t Js.readonly_prop
  method center : bool Js.t Js.readonly_prop
end

let run (input : input Js.t) =
  let num = Js.float_of_number in
  let next = Random.mulberry32 input##.seed in
  let int n = int_of_float (Float.floor (next () *. float_of_int n)) in
  let count = input##.nodes and coincident = input##.coincident in
  let world = num input##.world and salt = num input##.salt in
  let last = ref None in
  let nodes =
    Array.init count (fun i ->
        let x = (next () *. world) +. salt in
        let y = (next () *. world) +. salt in
        let x, y =
          match !last with
          | Some (x, y) when coincident > 0 && i mod coincident = 1 -> (x, y)
          | _ -> (x, y)
        in
        last := Some (x, y);
        { Quadtree.index = 0; body = { x; y; vx = nan; vy = nan } })
  in
  let links =
    if count > 0 then
      Array.init input##.links (fun _ ->
          let source_id = int count in
          let target_id = int count in
          { Forces.source_id; target_id })
    else [||]
  in

  let simulation =
    Simulation.make nodes ~alpha_decay:(num input##.alphaDecay)
      ~velocity_decay:(num input##.velocityDecay)
  in
  let distance_max = num input##.distanceMax in
  let distance_max = if distance_max > 0. then Some distance_max else None in
  Simulation.force simulation "charge"
    (Forces.many_body ?distance_max ~strength:(num input##.charge) ~theta:(num input##.theta) ());
  if input##.links > 0 then
    Simulation.force simulation "link"
      (Forces.link links ~distance:(num input##.distance) ~iterations:input##.linkIterations);
  if num input##.radius > 0. then
    Simulation.force simulation "collide"
      (Forces.collide ~radius:(num input##.radius) ~iterations:input##.collideIterations);
  let gravity = num input##.gravity in
  if gravity > 0. then begin
    Simulation.force simulation "x" (Forces.x salt ~strength:gravity);
    Simulation.force simulation "y" (Forces.y salt ~strength:gravity)
  end;
  if Js.to_bool input##.center then Simulation.force simulation "center" (Forces.center salt salt);
  Simulation.tick simulation input##.ticks;

  let out = Array.make (1 + (4 * count)) simulation.alpha in
  Array.iteri
    (fun i { Quadtree.body = { x; y; vx; vy }; _ } ->
      let at = 1 + (4 * i) in
      out.(at) <- x;
      out.(at + 1) <- y;
      out.(at + 2) <- vx;
      out.(at + 3) <- vy)
    nodes;
  Js.array out

let () = Js.export "run" (Js.wrap_callback run)
