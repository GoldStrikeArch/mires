module Simulation exposing (Simulation, force, make, tick)

{-| simulation.js of d3-force 3.0.1, without its timer and events: `alpha`, the named forces in
insertion order, and `tick`.
-}

import Array exposing (Array)
import Forces exposing (Force, World)
import Quadtree exposing (Node)
import Random


type alias Simulation =
    { alpha : Float
    , alphaTarget : Float
    , alphaDecay : Float
    , velocityDecay : Float
    , forces : List ( String, Force )
    , world : World
    }


{-| `forceSimulation(nodes).alphaDecay(alphaDecay).velocityDecay(velocityDecay)`
-}
make : { alphaDecay : Float, velocityDecay : Float } -> Array { x : Float, y : Float } -> Simulation
make options points =
    { alpha = 1
    , alphaTarget = 0
    , alphaDecay = options.alphaDecay
    , velocityDecay = 1 - options.velocityDecay
    , forces = []
    , world =
        { nodes = Array.indexedMap (\i { x, y } -> { index = i, x = x, y = y, vx = 0, vy = 0 }) points
        , seed = Random.lcgStart
        }
    }


{-| Initialises a force with the nodes and adds it.
-}
force : String -> (Array Node -> Force) -> Simulation -> Simulation
force name initialize simulation =
    { simulation | forces = simulation.forces ++ [ ( name, initialize simulation.world.nodes ) ] }


tick : Int -> Simulation -> Simulation
tick iterations simulation =
    if iterations <= 0 then
        simulation

    else
        let
            alpha =
                simulation.alpha + (simulation.alphaTarget - simulation.alpha) * simulation.alphaDecay

            world =
                List.foldl (\( _, apply ) -> apply alpha) simulation.world simulation.forces
        in
        tick (iterations - 1)
            { simulation
                | alpha = alpha
                , world = { nodes = Array.map (move simulation.velocityDecay) world.nodes, seed = world.seed }
            }


move : Float -> Node -> Node
move velocityDecay node =
    let
        vx =
            node.vx * velocityDecay

        vy =
            node.vy * velocityDecay
    in
    { index = node.index, x = node.x + vx, y = node.y + vy, vx = vx, vy = vy }
