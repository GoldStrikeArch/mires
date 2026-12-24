module NestingGraph exposing (cleanup, run)

{-| nesting-graph.ts on a flat graph: a root node with an edge to every other node, which makes the
graph connected for the ranker. A cluster is an error.
-}

import Dict exposing (Dict)
import Graph
import Label exposing (Dummy(..), Layout, edge, newEdge, newNode, updateEdge)
import Util


treeDepths : Layout -> Dict String Int
treeDepths l =
    let
        dfs depth v depths =
            Dict.insert v depth (List.foldl (dfs (depth + 1)) depths (Graph.children v l.g))
    in
    List.foldl (dfs 1) Dict.empty (Graph.children Graph.root l.g)


sumWeights : Layout -> Int
sumWeights l =
    List.foldl (\e sum -> sum + (edge l e).weight) 0 (Graph.edges l.g)


run : Layout -> Result String Layout
run l0 =
    let
        ( root, l1 ) =
            Util.addDummyNode RootDummy (newNode 0 0) "_root" l0

        height =
            Util.maxOf (Dict.values (treeDepths l1)) - 1

        nodeSep =
            2 * height + 1

        stretch e =
            updateEdge e (\label -> { label | minlen = label.minlen * nodeSep })

        l2 =
            List.foldl stretch l1 (Graph.edges l1.g)

        connect _ v l =
            if v == root then
                l

            else
                let
                    label =
                        newEdge 0
                in
                Label.addEdge root v Nothing { label | minlen = nodeSep } l

        top =
            Graph.children Graph.root l2.g

        graphLabel =
            l2.label
    in
    if List.all (\v -> List.isEmpty (Graph.children v l2.g)) top then
        Ok
            (List.foldl (connect (sumWeights l2 + 1))
                { l2 | label = { graphLabel | nestingRoot = root, nodeRankFactor = nodeSep } }
                top
            )

    else
        Err "clusters are not part of this port"


cleanup : Layout -> Layout
cleanup l0 =
    let
        graphLabel =
            l0.label

        l1 =
            { l0 | g = Graph.removeNode graphLabel.nestingRoot l0.g, label = { graphLabel | nestingRoot = "" } }

        drop e l =
            if (edge l e).nestingEdge then
                { l | g = Graph.removeEdge e l.g }

            else
                l
    in
    List.foldl drop l1 (Graph.edges l1.g)
