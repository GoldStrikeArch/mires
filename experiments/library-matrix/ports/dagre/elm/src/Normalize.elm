module Normalize exposing (run, undo)

{-| normalize.ts: splits long edges into chains of dummy nodes between adjacent ranks.
-}

import Graph exposing (EdgeObj)
import Label exposing (Dummy(..), Layout, Node, Point, edge, isDummy, newEdge, newNode, node, updateEdge)
import Util


normalizeEdge : EdgeObj -> Layout -> Layout
normalizeEdge e l0 =
    let
        vRank =
            (node l0 e.v).rank

        wRank =
            (node l0 e.w).rank

        label =
            edge l0 e

        index =
            Maybe.withDefault -1 (Graph.label e l0.g)

        attrs : Int -> Node
        attrs rank =
            let
                isLabel =
                    case label.labelRank of
                        Just labelRank ->
                            labelRank == rank

                        Nothing ->
                            False

                plain =
                    if isLabel then
                        newNode label.width label.height

                    else
                        newNode 0 0
            in
            { plain
                | rank = rank
                , edgeLabel = index
                , edgeObj = Just e
                , labelpos =
                    if isLabel then
                        Just label.labelpos

                    else
                        Nothing
            }

        dummyKind rank =
            if label.labelRank == Just rank then
                LabelDummy

            else
                EdgeDummy

        chain v rank l =
            if rank >= wRank then
                Label.addEdge v e.w e.name (newEdge label.weight) l

            else
                let
                    ( dummy, l1 ) =
                        Util.addDummyNode (dummyKind rank) (attrs rank) "_d" l

                    l2 =
                        Label.addEdge v dummy e.name (newEdge label.weight) l1

                    graphLabel =
                        l2.label
                in
                chain dummy
                    (rank + 1)
                    (if rank == vRank + 1 then
                        { l2 | label = { graphLabel | dummyChains = dummy :: graphLabel.dummyChains } }

                     else
                        l2
                    )
    in
    if wRank == vRank + 1 then
        l0

    else
        chain e.v (vRank + 1) { l0 | g = Graph.removeEdge e l0.g }


run : Layout -> Layout
run l0 =
    let
        graphLabel =
            l0.label

        l1 =
            List.foldl normalizeEdge { l0 | label = { graphLabel | dummyChains = [] } } (Graph.edges l0.g)

        split =
            l1.label
    in
    { l1 | label = { split | dummyChains = List.reverse split.dummyChains } }


{-| Turns the chains back into edges, whose points are the places of the dummies.
-}
undo : Layout -> Layout
undo l0 =
    let
        restore first l =
            let
                start =
                    node l first
            in
            case start.edgeObj of
                Just e ->
                    unlink e first start [] { l | g = Graph.setEdge e.v e.w e.name start.edgeLabel l.g }

                Nothing ->
                    l
    in
    List.foldl restore l0 l0.label.dummyChains


unlink : EdgeObj -> String -> Node -> List Point -> Layout -> Layout
unlink e v n points l =
    if isDummy n then
        case Graph.successors v l.g of
            w :: _ ->
                let
                    point =
                        { x = n.x, y = n.y }

                    removed =
                        { g = Graph.removeNode v l.g, nodes = l.nodes, edges = l.edges, label = l.label, counter = l.counter }

                    next =
                        case n.dummy of
                            LabelDummy ->
                                updateEdge e
                                    (\label -> { label | position = Just point, width = n.width, height = n.height })
                                    removed

                            _ ->
                                removed
                in
                unlink e w (node next w) (point :: points) next

            [] ->
                l

    else
        updateEdge e (\label -> { label | points = List.reverse points }) l
