module Util exposing
    ( addDummyNode
    , asNonCompoundGraph
    , buildLayerMatrix
    , intersectRect
    , maxInt
    , maxOf
    , maxRank
    , normalizeRanks
    , removeEmptyRanks
    , uniqueId
    )

{-| util.ts
-}

import Array exposing (Array)
import Graph exposing (Graph)
import Label exposing (Dummy, Layout, Node, Point, noRank, node, setRank, updateNode)


maxInt : Int
maxInt =
    2147483647


{-| A generated name and the counter after it.
-}
uniqueId : String -> Int -> ( String, Int )
uniqueId prefix counter =
    ( prefix ++ String.fromInt (counter + 1), counter + 1 )


addDummyNode : Dummy -> Node -> String -> Layout -> ( String, Layout )
addDummyNode dummy n prefix l =
    let
        free v counter =
            if Graph.hasNode v l.g then
                let
                    ( next, after ) =
                        uniqueId prefix counter
                in
                free next after

            else
                ( v, counter )

        ( name, used ) =
            free prefix l.counter
    in
    ( name
    , Label.addNode name
        { n | dummy = dummy }
        { g = l.g, nodes = l.nodes, edges = l.edges, label = l.label, counter = used }
    )


minOf : List Int -> Int
minOf ranks =
    List.foldl min maxInt ranks


maxOf : List Int -> Int
maxOf ranks =
    List.foldl max noRank ranks


maxRank : Layout -> Int
maxRank l =
    maxOf
        (List.map
            (\v ->
                let
                    { rank } =
                        node l v
                in
                if rank == -2147483648 then
                    0

                else
                    rank
            )
            (Graph.nodes l.g)
        )


{-| `array[i] = value`, where `i` may lie past the end.
-}
put : Int -> a -> a -> Array a -> Array a
put i hole value array =
    let
        missing =
            i - Array.length array
    in
    if missing < 0 then
        Array.set i value array

    else if missing == 0 then
        Array.push value array

    else
        Array.push value (Array.append array (Array.repeat missing hole))


{-| The nodes by rank and order.
-}
buildLayerMatrix : Layout -> List (List String)
buildLayerMatrix l =
    let
        place v layering =
            let
                n =
                    node l v
            in
            case Array.get n.rank layering of
                Just layer ->
                    Array.set n.rank (put n.order "" v layer) layering

                Nothing ->
                    layering
    in
    Graph.nodes l.g
        |> List.foldl place (Array.repeat (maxRank l + 1) Array.empty)
        |> Array.foldr (\layer rest -> Array.toList layer :: rest) []


normalizeRanks : Layout -> Layout
normalizeRanks l =
    let
        least =
            minOf
                (List.map
                    (\v ->
                        let
                            { rank } =
                                node l v
                        in
                        if rank == -2147483648 then
                            maxInt

                        else
                            rank
                    )
                    (Graph.nodes l.g)
                )

        shift n =
            if n.rank == -2147483648 then
                n

            else
                setRank (n.rank - least) n
    in
    List.foldl (\v -> updateNode v shift) l (Graph.nodes l.g)


removeEmptyRanks : Layout -> Layout
removeEmptyRanks l =
    let
        offset =
            Graph.nodes l.g
                |> List.map (\v -> (node l v).rank)
                |> List.filter (\rank -> rank /= -2147483648)
                |> minOf

        collect v layers =
            let
                rank =
                    (node l v).rank - offset
            in
            case Array.get rank layers of
                Just layer ->
                    Array.set rank (v :: layer) layers

                Nothing ->
                    put rank [] [ v ] layers

        close layer ( i, delta, after ) =
            if List.isEmpty layer then
                if modBy l.label.nodeRankFactor i /= 0 then
                    ( i + 1, delta - 1, after )

                else
                    ( i + 1, delta, after )

            else if delta /= 0 then
                ( i + 1, delta, List.foldl (\v -> updateNode v (\n -> setRank (n.rank + delta) n)) after layer )

            else
                ( i + 1, delta, after )

        ( _, _, closed ) =
            Array.foldl close ( 0, 0, l ) (List.foldl collect Array.empty (Graph.nodes l.g))
    in
    closed


{-| The layout graph without its hierarchy. It shares the labels.
-}
asNonCompoundGraph : Layout -> Graph Int Int
asNonCompoundGraph l =
    let
        copyNode v simplified =
            if List.isEmpty (Graph.children v l.g) then
                Graph.setNode v (Maybe.withDefault -1 (Graph.node v l.g)) simplified

            else
                simplified

        copyEdge e =
            Graph.setEdge e.v e.w e.name (Maybe.withDefault -1 (Graph.label e l.g))

        withNodes =
            List.foldl copyNode
                (Graph.empty { directed = True, multigraph = l.g.multigraph, compound = False } (\_ -> -1))
                (Graph.nodes l.g)
    in
    List.foldl copyEdge withNodes (Graph.edges l.g)


{-| The point where the line from the centre of the rectangle to the point crosses its border.
-}
intersectRect : Node -> Point -> Point
intersectRect rect point =
    let
        dx =
            point.x - rect.x

        dy =
            point.y - rect.y

        w =
            rect.width / 2

        h =
            rect.height / 2
    in
    if dx == 0 || abs dy * w > abs dx * h then
        let
            signed =
                if dy < 0 then
                    -h

                else
                    h
        in
        { x = rect.x + signed * dx / dy, y = rect.y + signed }

    else
        let
            signed =
                if dx < 0 then
                    -w

                else
                    w
        in
        { x = rect.x + signed, y = rect.y + signed * dy / dx }
