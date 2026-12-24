module Acyclic exposing (run, undo)

{-| acyclic.ts: reverses the edges that close a cycle in a depth-first walk.
-}

import Graph exposing (EdgeObj, Graph)
import Label exposing (Layout, edge, updateEdge)
import Set exposing (Set)
import Util


type alias Walk =
    { visited : Set String, stack : Set String, fas : List EdgeObj }


dfsFas : Graph Int Int -> List EdgeObj
dfsFas g =
    let
        dfs : String -> Walk -> Walk
        dfs v state =
            if Set.member v state.visited then
                state

            else
                let
                    after =
                        List.foldl follow
                            { visited = Set.insert v state.visited, stack = Set.insert v state.stack, fas = state.fas }
                            (Graph.outEdges v g)
                in
                { visited = after.visited, stack = Set.remove v after.stack, fas = after.fas }

        follow : EdgeObj -> Walk -> Walk
        follow e state =
            if Set.member e.w state.stack then
                { visited = state.visited, stack = state.stack, fas = e :: state.fas }

            else
                dfs e.w state

        fromSources =
            List.foldl dfs { visited = Set.empty, stack = Set.empty, fas = [] } (Graph.sources g)
    in
    List.reverse (List.foldl dfs fromSources (Graph.nodes g)).fas


{-| Takes the edge out and adds it again in the other direction, under another name.
-}
turn : EdgeObj -> Maybe String -> Layout -> Layout
turn e name l =
    case Graph.label e l.g of
        Just index ->
            { l | g = Graph.setEdge e.w e.v name index (Graph.removeEdge e l.g) }

        Nothing ->
            l


run : Layout -> Layout
run l0 =
    let
        reverse e l =
            let
                ( name, counter ) =
                    Util.uniqueId "rev" l.counter

                marked =
                    updateEdge e (\label -> { label | forwardName = e.name, reversed = True }) l
            in
            turn e (Just name) { marked | counter = counter }
    in
    List.foldl reverse l0 (dfsFas l0.g)


undo : Layout -> Layout
undo l0 =
    let
        restore e l =
            let
                label =
                    edge l e
            in
            if label.reversed then
                turn e label.forwardName (updateEdge e (\old -> { old | forwardName = Nothing, reversed = False }) l)

            else
                l
    in
    List.foldl restore l0 (Graph.edges l0.g)
