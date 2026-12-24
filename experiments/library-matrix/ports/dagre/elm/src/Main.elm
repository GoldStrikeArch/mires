port module Main exposing (main)

{-| Entry of the Elm port: the seeded program of libraries/dagre/reference.mjs, one per message.
-}

import Bitwise
import Graph exposing (Graph)
import Json.Decode as D
import Json.Encode as E
import Label exposing (Point, Side(..))
import Layout exposing (InputEdge, InputGraph, InputNode)
import Platform
import Random


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


type alias Input =
    { seed : Int
    , salt : Int
    , graphs : Int
    , nodes : Int
    , window : Int
    , dense : Int
    , labels : Int
    , rankdir : String
    , nodesep : Float
    , ranksep : Float
    , detail : Bool
    }


decoder : D.Decoder Input
decoder =
    let
        and key field =
            D.map2 (|>) (D.field key field)
    in
    D.succeed Input
        |> and "seed" D.int
        |> and "salt" D.int
        |> and "graphs" D.int
        |> and "nodes" D.int
        |> and "window" D.int
        |> and "dense" D.int
        |> and "labels" D.int
        |> and "rankdir" D.string
        |> and "nodesep" D.float
        |> and "ranksep" D.float
        |> and "detail" D.bool


{-| The states of the two generators: `shape` draws the graph and `size` the boxes.
-}
type alias Draws =
    { shape : Int, size : Int }


name : Int -> String
name i =
    "n" ++ String.fromInt i


buildNodes : Int -> Int -> Int -> Graph InputNode InputEdge -> ( Graph InputNode InputEdge, Int )
buildNodes count i size graph =
    if i >= count then
        ( graph, size )

    else
        let
            ( width, size1 ) =
                Random.int 160 size

            ( height, size2 ) =
                Random.int 40 size1
        in
        buildNodes count
            (i + 1)
            size2
            (Graph.setNode (name i)
                { width = toFloat (40 + width), height = toFloat (24 + height), x = 0, y = 0, rank = 0, order = 0 }
                graph
            )


drawLabel : Input -> Draws -> ( InputEdge, Draws )
drawLabel input draws =
    let
        ( chance, shape1 ) =
            Random.int 100 draws.shape
    in
    if chance < input.labels then
        let
            ( width, size ) =
                Random.int 60 draws.size

            ( minlen, shape2 ) =
                Random.int 2 shape1

            ( weight, shape3 ) =
                Random.int 3 shape2

            ( side, shape4 ) =
                Random.int 3 shape3
        in
        ( { weight = 1 + weight
          , minlen = Just (1 + minlen)
          , width = Just (toFloat (20 + width))
          , height = Just 14
          , labelpos =
                Just
                    (case side of
                        0 ->
                            Left

                        1 ->
                            Center

                        _ ->
                            Right
                    )
          , points = []
          , position = Nothing
          }
        , { shape = shape4, size = size }
        )

    else
        let
            ( weight, shape2 ) =
                Random.int 2 shape1
        in
        ( { weight = 1 + weight
          , minlen = Nothing
          , width = Nothing
          , height = Nothing
          , labelpos = Nothing
          , points = []
          , position = Nothing
          }
        , { shape = shape2, size = draws.size }
        )


buildEdges : Input -> Int -> Draws -> Graph InputNode InputEdge -> Graph InputNode InputEdge
buildEdges input i draws graph =
    if i >= input.nodes then
        graph

    else
        let
            ( chance, shape1 ) =
                Random.int 100 draws.shape

            parents =
                if chance < input.dense then
                    2

                else
                    1

            ( withParents, draws1 ) =
                addParents input i parents 0 { shape = shape1, size = draws.size } graph

            ( odd, shape2 ) =
                Random.int 100 draws1.shape
        in
        if odd < 3 then
            let
                ( target, shape3 ) =
                    Random.int i shape2

                ( label, draws2 ) =
                    drawLabel input { shape = shape3, size = draws1.size }
            in
            buildEdges input (i + 1) draws2 (Graph.setEdge (name i) (name target) (Just "back") label withParents)

        else if odd < 5 then
            let
                ( label, draws2 ) =
                    drawLabel input { shape = shape2, size = draws1.size }
            in
            buildEdges input (i + 1) draws2 (Graph.setEdge (name i) (name i) (Just "self") label withParents)

        else
            buildEdges input (i + 1) { shape = shape2, size = draws1.size } withParents


addParents : Input -> Int -> Int -> Int -> Draws -> Graph InputNode InputEdge -> ( Graph InputNode InputEdge, Draws )
addParents input i parents k draws graph =
    if k >= parents then
        ( graph, draws )

    else
        let
            ( back, shape ) =
                Random.int input.window draws.shape

            ( label, after ) =
                drawLabel input { shape = shape, size = draws.size }
        in
        addParents input
            i
            parents
            (k + 1)
            after
            (Graph.setEdge (name (max 0 (i - 1 - back))) (name i) (Just ("e" ++ String.fromInt k)) label graph)


build : Input -> Int -> InputGraph
build input seed =
    let
        empty =
            Graph.empty { directed = True, multigraph = True, compound = False }
                (\_ -> { width = 0, height = 0, x = 0, y = 0, rank = 0, order = 0 })

        ( withNodes, size ) =
            buildNodes input.nodes 0 (seed + input.salt) empty
    in
    { graph = buildEdges input 1 { shape = seed, size = size } withNodes
    , rankdir = input.rankdir
    , nodesep = input.nodesep
    , ranksep = input.ranksep
    , marginx = 8
    , marginy = 8
    , width = 0
    , height = 0
    , previous = Nothing
    }


{-| The value may be fractional; the sum is truncated to 32 bits.
-}
mix : Float -> Int -> Int
mix value h =
    truncate (toFloat (Bitwise.or 0 (h * 31)) + value)


type alias Totals =
    { hash : Int, points : Int, sumX : Float, sumY : Float }


addPoint : Point -> Totals -> Totals
addPoint { x, y } totals =
    { hash = mix (y * 64) (mix (x * 64) totals.hash)
    , points = totals.points + 1
    , sumX = totals.sumX + x
    , sumY = totals.sumY + y
    }


row : List E.Value -> E.Value
row =
    E.list identity


summarize : Input -> InputGraph -> E.Value
summarize input { graph, width, height } =
    let
        nodes =
            List.filterMap (\v -> Maybe.map (Tuple.pair v) (Graph.node v graph)) (Graph.nodes graph)

        edges =
            List.filterMap (\e -> Maybe.map (Tuple.pair e) (Graph.label e graph)) (Graph.edges graph)

        nodeHash =
            List.foldl
                (\( _, n ) hash ->
                    hash |> mix (n.x * 64) |> mix (n.y * 64) |> mix (toFloat n.rank) |> mix (toFloat n.order)
                )
                0
                nodes

        totals =
            List.foldl (\( _, label ) sums -> List.foldl addPoint sums label.points)
                { hash = nodeHash, points = 0, sumX = 0, sumY = 0 }
                edges

        pair { x, y } =
            row [ E.float x, E.float y ]

        nodeRow ( v, n ) =
            row [ E.string v, E.float n.x, E.float n.y, E.int n.rank, E.int n.order ]

        edgeRow ( e, label ) =
            row
                [ E.string e.v
                , E.string e.w
                , E.string (Maybe.withDefault "" e.name)
                , Maybe.withDefault (row []) (Maybe.map pair label.position)
                , E.list pair label.points
                ]
    in
    row
        ([ E.int graph.nodeCount
         , E.int graph.edgeCount
         , E.int totals.points
         , E.float width
         , E.float height
         , E.float totals.sumX
         , E.float totals.sumY
         , E.int totals.hash
         ]
            ++ (if input.detail then
                    [ E.list nodeRow nodes, E.list edgeRow edges ]

                else
                    []
               )
        )


{-| The counter of generated names runs on from graph to graph.
-}
run : Input -> Int -> Int -> List E.Value -> Result String E.Value
run input index counter done =
    if index >= input.graphs then
        Ok (row (List.reverse done))

    else
        case Layout.layout { corePath = Nothing, constraints = [] } (build input (input.seed + index)) counter of
            Ok ( graph, after ) ->
                run input (index + 1) after (summarize input graph :: done)

            Err message ->
                Err message


respond : D.Value -> E.Value
respond value =
    case D.decodeValue decoder value of
        Err error ->
            E.object [ ( "error", E.string (D.errorToString error) ) ]

        Ok input ->
            case run input 0 0 [] of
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
