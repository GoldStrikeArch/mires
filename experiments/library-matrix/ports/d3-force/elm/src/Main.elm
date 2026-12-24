port module Main exposing (main)

{-| Entry of the Elm port: the seeded program of libraries/d3-force/reference.mjs, one per message.
-}

import Array
import Forces
import Json.Decode as D
import Json.Encode as E
import Platform
import Random
import Simulation exposing (Simulation)


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


type alias Input =
    { seed : Int
    , salt : Float
    , nodes : Int
    , links : Int
    , world : Float
    , coincident : Int
    , ticks : Int
    , alphaDecay : Float
    , velocityDecay : Float
    , charge : Float
    , theta : Float
    , distanceMax : Float
    , distance : Float
    , linkIterations : Int
    , radius : Float
    , collideIterations : Int
    , gravity : Float
    , center : Bool
    }


decoder : D.Decoder Input
decoder =
    let
        and name field =
            D.map2 (|>) (D.field name field)
    in
    D.succeed Input
        |> and "seed" D.int
        |> and "salt" D.float
        |> and "nodes" D.int
        |> and "links" D.int
        |> and "world" D.float
        |> and "coincident" D.int
        |> and "ticks" D.int
        |> and "alphaDecay" D.float
        |> and "velocityDecay" D.float
        |> and "charge" D.float
        |> and "theta" D.float
        |> and "distanceMax" D.float
        |> and "distance" D.float
        |> and "linkIterations" D.int
        |> and "radius" D.float
        |> and "collideIterations" D.int
        |> and "gravity" D.float
        |> and "center" D.bool


type alias Position =
    { x : Float, y : Float }


{-| Draws the nodes, last first, and returns the state of the generator with them.
-}
drawNodes : Input -> Int -> Int -> List Position -> ( List Position, Int )
drawNodes input i state done =
    if i >= input.nodes then
        ( done, state )

    else
        let
            stateX =
                Random.mulberry32 state

            stateY =
                Random.mulberry32 stateX

            drawn =
                { x = Random.mulberryValue stateX * input.world + input.salt
                , y = Random.mulberryValue stateY * input.world + input.salt
                }

            position =
                case done of
                    previous :: _ ->
                        if input.coincident > 0 && modBy input.coincident i == 1 then
                            { x = previous.x, y = previous.y }

                        else
                            drawn

                    [] ->
                        drawn
        in
        drawNodes input (i + 1) stateY (position :: done)


drawLinks : Int -> Int -> Int -> List { source : Int, target : Int } -> List { source : Int, target : Int }
drawLinks count remaining state done =
    if remaining <= 0 then
        List.reverse done

    else
        let
            stateSource =
                Random.mulberry32 state

            stateTarget =
                Random.mulberry32 stateSource

            int drawn =
                floor (Random.mulberryValue drawn * toFloat count)
        in
        drawLinks count (remaining - 1) stateTarget ({ source = int stateSource, target = int stateTarget } :: done)


run : Input -> Result String E.Value
run input =
    let
        ( positions, state ) =
            drawNodes input 0 input.seed []

        links =
            if input.nodes > 0 then
                drawLinks input.nodes input.links state []

            else
                []

        when condition change simulation =
            if condition then
                change simulation

            else
                simulation

        charge =
            Forces.manyBody
                { strength = input.charge
                , theta = input.theta
                , distanceMax =
                    if input.distanceMax > 0 then
                        input.distanceMax

                    else
                        1 / 0
                }

        withLinks : Simulation -> Result String Simulation
        withLinks simulation =
            if input.links > 0 then
                Forces.link { distance = input.distance, iterations = input.linkIterations } links simulation.world.nodes
                    |> Result.map (\linked -> Simulation.force "link" (\_ -> linked) simulation)

            else
                Ok simulation
    in
    Simulation.make { alphaDecay = input.alphaDecay, velocityDecay = input.velocityDecay } (Array.fromList (List.reverse positions))
        |> Simulation.force "charge" charge
        |> withLinks
        |> Result.map
            (when (input.radius > 0) (Simulation.force "collide" (Forces.collide { radius = input.radius, iterations = input.collideIterations }))
                >> when (input.gravity > 0) (Simulation.force "x" (Forces.positionX input.salt input.gravity))
                >> when (input.gravity > 0) (Simulation.force "y" (Forces.positionY input.salt input.gravity))
                >> when input.center (Simulation.force "center" (\_ -> Forces.center input.salt input.salt))
                >> Simulation.tick input.ticks
                >> output
            )


output : Simulation -> E.Value
output simulation =
    E.list E.float
        (simulation.alpha
            :: Array.foldr (\node rest -> node.x :: node.y :: node.vx :: node.vy :: rest) [] simulation.world.nodes
        )


respond : D.Value -> E.Value
respond value =
    case D.decodeValue decoder value of
        Err error ->
            E.object [ ( "error", E.string (D.errorToString error) ) ]

        Ok input ->
            case run input of
                Ok result ->
                    E.object [ ( "ok", result ) ]

                Err message ->
                    E.object [ ( "error", E.string message ) ]


main : Program () () D.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (respond value) )
        , subscriptions = \_ -> request identity
        }
