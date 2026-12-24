(* simulation.js of d3-force 3.0.1, without its timer and events: [alpha], the named forces in
   insertion order, and [tick]. *)

open Quadtree

type t =
  { nodes : node array
  ; mutable alpha : float
  ; alpha_target : float
  ; alpha_decay : float
  ; velocity_decay : float
  ; mutable forces : (string * Forces.force) list
  ; random : Random.t
  }

(* [forceSimulation(nodes).alphaDecay(alpha_decay).velocityDecay(velocity_decay)] *)
let make nodes ~alpha_decay ~velocity_decay =
  Array.iteri
    (fun i node ->
      node.index <- i;
      let body = node.body in
      if Float.is_nan body.vx || Float.is_nan body.vy then begin
        body.vx <- 0.;
        body.vy <- 0.
      end)
    nodes;
  { nodes
  ; alpha = 1.
  ; alpha_target = 0.
  ; alpha_decay
  ; velocity_decay = 1. -. velocity_decay
  ; forces = []
  ; random = Random.lcg ()
  }

let force simulation name (force : Forces.force) =
  force.initialize simulation.nodes simulation.random;
  simulation.forces <- simulation.forces @ [ (name, force) ]

let tick simulation iterations =
  let { nodes; velocity_decay; _ } = simulation in
  for _ = 1 to iterations do
    simulation.alpha <-
      simulation.alpha
      +. ((simulation.alpha_target -. simulation.alpha) *. simulation.alpha_decay);
    List.iter (fun (_, (force : Forces.force)) -> force.apply simulation.alpha) simulation.forces;
    for i = 0 to Array.length nodes - 1 do
      let node = (Array.unsafe_get nodes i).body in
      node.vx <- node.vx *. velocity_decay;
      node.x <- node.x +. node.vx;
      node.vy <- node.vy *. velocity_decay;
      node.y <- node.y +. node.vy
    done
  done
