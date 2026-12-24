module Order exposing (Constraint, run)

{-| order/: orders the nodes within each rank by barycenter sweeps over layer graphs.
-}

import Array exposing (Array)
import Dict exposing (Dict)
import Graph exposing (EdgeObj, Graph)
import Label exposing (Dummy(..), Edge, Layout, Node, edge, edgeOf, node, nodeOf, setOrder)
import OrderedDict exposing (OrderedDict)
import Set exposing (Set)
import Util


type alias Weight =
    { weight : Int }


{-| A layer graph shares the node labels of the layout graph; its edge labels never change.
-}
type alias LayerGraph =
    { root : String, g : Graph Int Weight }


type alias ConstraintGraph =
    Graph () ()


type alias Constraint =
    { left : String, right : String }


{-| The nodes of an earlier layout, which only dynamic layout would pass; this port has none.
-}
type OldNodes
    = NoOldNodes


compareByOldOrder : OldNodes -> Node -> Node -> Order
compareByOldOrder oldNodes _ _ =
    case oldNodes of
        NoOldNodes ->
            EQ



-- INIT-ORDER.TS


type alias Layers =
    { visited : Set String, layers : Array (List String) }


initOrder : OldNodes -> Layout -> List (List String)
initOrder oldNodes l =
    let
        simpleNodes =
            List.filter (\v -> List.isEmpty (Graph.children v l.g)) (Graph.nodes l.g)

        maxRank =
            Util.maxOf (List.map (\v -> (node l v).rank) simpleNodes)

        dfs : String -> Layers -> Layers
        dfs v state =
            if Set.member v state.visited then
                state

            else
                let
                    { rank } =
                        node l v
                in
                List.foldl dfs
                    { visited = Set.insert v state.visited
                    , layers =
                        case Array.get rank state.layers of
                            Just layer ->
                                Array.set rank (v :: layer) state.layers

                            Nothing ->
                                state.layers
                    }
                    (List.sortWith
                        (\a b -> compareByOldOrder oldNodes (node l a) (node l b))
                        (Graph.successors v l.g)
                    )

        filled =
            List.foldl dfs
                { visited = Set.empty, layers = Array.repeat (maxRank + 1) [] }
                (List.sortBy (\v -> (node l v).rank) simpleNodes)
    in
    List.map List.reverse (Array.toList filled.layers)



-- CROSS-COUNT.TS


type alias SouthEntry =
    { pos : Int, weight : Int }


twoLayerCrossCount : Layout -> List String -> List String -> Int
twoLayerCrossCount l north south =
    let
        southPos =
            Tuple.second (List.foldl (\v ( i, pos ) -> ( i + 1, Dict.insert v i pos )) ( 0, Dict.empty ) south)

        entry : EdgeObj -> SouthEntry
        entry e =
            { pos = Maybe.withDefault 0 (Dict.get e.w southPos), weight = (edge l e).weight }

        southEntries =
            List.concatMap (\v -> List.sortBy .pos (List.map entry (Graph.outEdges v l.g))) north

        firstIndex =
            leaves (List.length south) 1

        count { pos, weight } ( tree, crossings ) =
            let
                index =
                    pos + firstIndex - 1

                ( after, weightSum ) =
                    climb index weight (addAt index weight tree) 0
            in
            ( after, crossings + weight * weightSum )
    in
    Tuple.second (List.foldl count ( Array.repeat (2 * firstIndex - 1) 0, 0 ) southEntries)


{-| The least power of two that is not below the length.
-}
leaves : Int -> Int -> Int
leaves length size =
    if size < length then
        leaves length (2 * size)

    else
        size


addAt : Int -> Int -> Array Int -> Array Int
addAt index weight tree =
    case Array.get index tree of
        Just sum ->
            Array.set index (sum + weight) tree

        Nothing ->
            tree


climb : Int -> Int -> Array Int -> Int -> ( Array Int, Int )
climb index weight tree weightSum =
    if index > 0 then
        let
            parent =
                (index - 1) // 2

            sum =
                if modBy 2 index == 1 then
                    weightSum + Maybe.withDefault 0 (Array.get (index + 1) tree)

                else
                    weightSum
        in
        climb parent weight (addAt parent weight tree) sum

    else
        ( tree, weightSum )


crossCount : Layout -> List (List String) -> Int
crossCount l layering =
    let
        go north rest crossings =
            case rest of
                south :: below ->
                    go south below (crossings + twoLayerCrossCount l north south)

                [] ->
                    crossings
    in
    case layering of
        first :: rest ->
            go first rest 0

        [] ->
            0



-- BARYCENTER.TS


{-| A node without edges into the fixed layer has no barycenter and weight 0.
-}
type alias BarycenterEntry =
    { v : String, barycenter : Maybe Float, weight : Int }


barycenter : Array Node -> Graph Int Weight -> List String -> List BarycenterEntry
barycenter nodes g movable =
    let
        add e ( sum, total ) =
            let
                weight =
                    weightOf g e
            in
            ( sum + weight * (nodeOf nodes g e.v).order, total + weight )
    in
    List.map
        (\v ->
            case Graph.inEdges v g of
                [] ->
                    { v = v, barycenter = Nothing, weight = 0 }

                edges ->
                    let
                        ( sum, total ) =
                            List.foldl add ( 0, 0 ) edges
                    in
                    { v = v, barycenter = Just (toFloat sum / toFloat total), weight = total }
        )
        movable


weightOf : Graph Int Weight -> EdgeObj -> Int
weightOf g e =
    case Graph.label e g of
        Just { weight } ->
            weight

        Nothing ->
            0



-- RESOLVE-CONFLICTS.TS


{-| `ins` holds the keys of entries, last added first; `outs` in order.
-}
type alias ConflictEntry =
    { indegree : Int
    , ins : List String
    , outs : List String
    , vs : List String
    , i : Int
    , barycenter : Maybe Float
    , weight : Int
    , merged : Bool
    }


type alias SortEntry =
    { vs : List String, i : Int, barycenter : Maybe Float, weight : Int }


type alias Conflicts =
    Dict String ConflictEntry


mergeEntries : ConflictEntry -> ConflictEntry -> ConflictEntry
mergeEntries target source =
    let
        weighted entry =
            case entry.barycenter of
                Just value ->
                    if entry.weight /= 0 then
                        value * toFloat entry.weight

                    else
                        0

                Nothing ->
                    0

        weight =
            target.weight + source.weight
    in
    { target
        | vs = source.vs ++ target.vs
        , barycenter = Just ((weighted target + weighted source) / toFloat weight)
        , weight = weight
        , i = min source.i target.i
    }


resolveConflicts : List BarycenterEntry -> ConstraintGraph -> List SortEntry
resolveConflicts entries constraints =
    let
        toConflict entry ( i, conflicts ) =
            ( i + 1
            , Dict.insert entry.v
                { indegree = 0
                , ins = []
                , outs = []
                , vs = [ entry.v ]
                , i = i
                , barycenter = entry.barycenter
                , weight = entry.weight
                , merged = False
                }
                conflicts
            )

        constrain e conflicts =
            case ( Dict.get e.v conflicts, Dict.get e.w conflicts ) of
                ( Just v, Just w ) ->
                    conflicts
                        |> Dict.insert e.v { v | outs = v.outs ++ [ e.w ] }
                        |> Dict.insert e.w { w | indegree = w.indegree + 1 }

                _ ->
                    conflicts

        mapped =
            List.foldl constrain
                (Tuple.second (List.foldl toConflict ( 0, Dict.empty ) entries))
                (Graph.edges constraints)

        -- The stack of sources, whose top is the last entry.
        addSource entry stack =
            case Dict.get entry.v mapped of
                Just conflict ->
                    if conflict.indegree == 0 then
                        entry.v :: stack

                    else
                        stack

                Nothing ->
                    stack
    in
    doResolveConflicts (List.foldl addSource [] entries) mapped []


doResolveConflicts : List String -> Conflicts -> List String -> List SortEntry
doResolveConflicts sources conflicts done =
    case sources of
        [] ->
            List.foldl
                (\key rest ->
                    case Dict.get key conflicts of
                        Just entry ->
                            if entry.merged then
                                rest

                            else
                                { vs = entry.vs, i = entry.i, barycenter = entry.barycenter, weight = entry.weight } :: rest

                        Nothing ->
                            rest
                )
                []
                done

        key :: rest ->
            case Dict.get key conflicts of
                Just entry ->
                    let
                        ( stack, after ) =
                            List.foldl (handleOut key)
                                ( rest, List.foldl (handleIn key) conflicts entry.ins )
                                entry.outs
                    in
                    doResolveConflicts stack after (key :: done)

                Nothing ->
                    doResolveConflicts rest conflicts done


handleIn : String -> String -> Conflicts -> Conflicts
handleIn vKey uKey conflicts =
    case ( Dict.get vKey conflicts, Dict.get uKey conflicts ) of
        ( Just v, Just u ) ->
            let
                inOrder =
                    case ( u.barycenter, v.barycenter ) of
                        ( Just x, Just y ) ->
                            x - y < 0

                        _ ->
                            False
            in
            if u.merged || inOrder then
                conflicts

            else
                conflicts
                    |> Dict.insert vKey (mergeEntries v u)
                    |> Dict.insert uKey { u | merged = True }

        _ ->
            conflicts


handleOut : String -> String -> ( List String, Conflicts ) -> ( List String, Conflicts )
handleOut vKey wKey ( stack, conflicts ) =
    case Dict.get wKey conflicts of
        Just w ->
            ( if w.indegree == 1 then
                wKey :: stack

              else
                stack
            , Dict.insert wKey { w | ins = vKey :: w.ins, indegree = w.indegree - 1 } conflicts
            )

        Nothing ->
            ( stack, conflicts )



-- SORT.TS


type alias Sorted =
    { vs : List String, barycenter : Maybe Float, weight : Int }


firstOf : SortEntry -> String
firstOf entry =
    case entry.vs of
        v :: _ ->
            v

        [] ->
            ""


compareWithOldOrder : OldNodes -> Array Node -> Graph Int Weight -> Bool -> SortEntry -> SortEntry -> Order
compareWithOldOrder oldNodes nodes g biasRight a b =
    let
        tie () =
            case compareByOldOrder oldNodes (nodeOf nodes g (firstOf a)) (nodeOf nodes g (firstOf b)) of
                EQ ->
                    if biasRight then
                        compare b.i a.i

                    else
                        compare a.i b.i

                byOldOrder ->
                    byOldOrder
    in
    case ( a.barycenter, b.barycenter ) of
        ( Just x, Just y ) ->
            if x - y < 0 then
                LT

            else if x - y > 0 then
                GT

            else
                tie ()

        _ ->
            tie ()


type alias Sorting =
    { vs : List (List String), unsortable : List SortEntry, index : Int, sum : Float, weight : Int }


{-| Puts the entries without a barycenter back at their old places. `vs` is in reverse.
-}
consumeUnsortable : Sorting -> Sorting
consumeUnsortable state =
    case state.unsortable of
        next :: rest ->
            if next.i <= state.index then
                consumeUnsortable
                    { vs = next.vs :: state.vs, unsortable = rest, index = state.index + 1, sum = state.sum, weight = state.weight }

            else
                state

        [] ->
            state


sort : OldNodes -> Array Node -> Graph Int Weight -> Bool -> List SortEntry -> OrderedDict SortEntry -> Sorted
sort oldNodes nodes g biasRight entries reversedPairs =
    let
        ( withBarycenter, without ) =
            List.partition
                (\entry ->
                    case entry.barycenter of
                        Just _ ->
                            True

                        Nothing ->
                            False
                )
                entries

        sortable =
            OrderedDict.foldl insertAfter
                (List.sortWith (compareWithOldOrder oldNodes nodes g biasRight) withBarycenter)
                reversedPairs

        place entry state =
            consumeUnsortable
                { vs = entry.vs :: state.vs
                , unsortable = state.unsortable
                , index = state.index + List.length entry.vs
                , sum = state.sum + Maybe.withDefault 0 entry.barycenter * toFloat entry.weight
                , weight = state.weight + entry.weight
                }

        -- The original sorts by falling index and takes from the end.
        start =
            consumeUnsortable { vs = [], unsortable = List.sortBy .i without, index = 0, sum = 0, weight = 0 }

        placed =
            List.foldl place start sortable
    in
    { vs = List.concat (List.reverse placed.vs)
    , barycenter =
        if placed.weight /= 0 then
            Just (placed.sum / toFloat placed.weight)

        else
            Nothing
    , weight = placed.weight
    }


{-| Puts the entry behind the one that starts with the key, or first when there is none.
-}
insertAfter : String -> SortEntry -> List SortEntry -> List SortEntry
insertAfter key entry list =
    let
        go before rest =
            case rest of
                first :: after ->
                    if firstOf first == key then
                        List.foldl (::) (first :: entry :: after) before

                    else
                        go (first :: before) after

                [] ->
                    entry :: list
    in
    go [] list



-- SORT-SUBGRAPH.TS


mergeBarycenters : BarycenterEntry -> Sorted -> BarycenterEntry
mergeBarycenters target other =
    case ( target.barycenter, other.barycenter ) of
        ( Just x, Just y ) ->
            let
                weight =
                    target.weight + other.weight
            in
            { v = target.v
            , barycenter = Just ((x * toFloat target.weight + y * toFloat other.weight) / toFloat weight)
            , weight = weight
            }

        ( Nothing, Just _ ) ->
            { v = target.v, barycenter = other.barycenter, weight = other.weight }

        ( _, Nothing ) ->
            target


expandSubgraphs : Dict String Sorted -> SortEntry -> SortEntry
expandSubgraphs subgraphs entry =
    { vs =
        List.concatMap
            (\v ->
                case Dict.get v subgraphs of
                    Just sorted ->
                        sorted.vs

                    Nothing ->
                        [ v ]
            )
            entry.vs
    , i = entry.i
    , barycenter = entry.barycenter
    , weight = entry.weight
    }


isEdgeDummy : Node -> Bool
isEdgeDummy n =
    case n.dummy of
        EdgeDummy ->
            True

        _ ->
            False


sameEdge : Node -> Node -> Bool
sameEdge a b =
    case ( a.edgeObj, b.edgeObj ) of
        ( Just x, Just y ) ->
            x.v == y.v && x.w == y.w

        _ ->
            False


type alias Pairs =
    OrderedDict SortEntry


{-| Takes one of two dummies of antiparallel edges out of the entries when they tie, and returns the
taken entries by the node that each follows.
-}
takeReversedPairs : Array Edge -> Array Node -> Graph Int Weight -> List SortEntry -> ( List SortEntry, Pairs )
takeReversedPairs edges nodes g start =
    let
        isReversed n =
            case Array.get n.edgeLabel edges of
                Just label ->
                    label.reversed

                Nothing ->
                    False

        -- Both loops of the original in one function: Elm turns only calls of a function to itself
        -- into a loop. `rest` are the entries after `entry`, `ahead` those of them that are still to
        -- compare with it, and `done` those before it, last first.
        go : List SortEntry -> SortEntry -> List SortEntry -> List SortEntry -> Pairs -> ( List SortEntry, Pairs )
        go done entry rest ahead pairs =
            case ahead of
                [] ->
                    case rest of
                        next :: after ->
                            go (entry :: done) next after after pairs

                        [] ->
                            ( List.reverse (entry :: done), pairs )

                other :: further ->
                    if not (ties entry other) then
                        go done entry rest further pairs

                    else
                        let
                            nameI =
                                firstOf entry

                            nameJ =
                                firstOf other

                            nodeI =
                                nodeOf nodes g nameI

                            nodeJ =
                                nodeOf nodes g nameJ
                        in
                        if not (isEdgeDummy nodeI && isEdgeDummy nodeJ && sameEdge nodeI nodeJ) then
                            go done entry rest further pairs

                        else if isReversed nodeI then
                            case rest of
                                next :: after ->
                                    go done next after after (OrderedDict.insert nameJ entry pairs)

                                [] ->
                                    ( List.reverse done, OrderedDict.insert nameJ entry pairs )

                        else if OrderedDict.member nameI pairs then
                            go done entry rest further pairs

                        else
                            go done
                                entry
                                (List.filter (\kept -> kept.i - other.i /= 0) rest)
                                further
                                (OrderedDict.insert nameI other pairs)
    in
    case start of
        first :: rest ->
            go [] first rest rest OrderedDict.empty

        [] ->
            ( [], OrderedDict.empty )


{-| Whether both have the same barycenter, other than zero.
-}
ties : SortEntry -> SortEntry -> Bool
ties a b =
    case a.barycenter of
        Just x ->
            case b.barycenter of
                Just y ->
                    x /= 0 && x - y == 0

                Nothing ->
                    False

        Nothing ->
            False


sortSubgraph : OldNodes -> Array Edge -> Array Node -> Graph Int Weight -> ConstraintGraph -> Bool -> String -> Sorted
sortSubgraph oldNodes edges nodes g constraints biasRight v =
    let
        merge entry ( entries, subgraphs ) =
            if List.isEmpty (Graph.children entry.v g) then
                ( entry :: entries, subgraphs )

            else
                let
                    sorted =
                        sortSubgraph oldNodes edges nodes g constraints biasRight entry.v
                in
                ( mergeBarycenters entry sorted :: entries, Dict.insert entry.v sorted subgraphs )

        ( reversedBarycenters, inner ) =
            List.foldl merge ( [], Dict.empty ) (barycenter nodes g (Graph.children v g))

        ( remaining, reversedPairs ) =
            resolveConflicts (List.reverse reversedBarycenters) constraints
                |> List.map (expandSubgraphs inner)
                |> takeReversedPairs edges nodes g
    in
    sort oldNodes nodes g biasRight remaining reversedPairs



-- BUILD-LAYER-GRAPH.TS


createRootNode : Layout -> ( String, Int )
createRootNode l =
    let
        go counter =
            let
                ( v, after ) =
                    Util.uniqueId "_root" counter
            in
            if Graph.hasNode v l.g then
                go after

            else
                ( v, after )
    in
    go l.counter


{-| The nodes of one rank, with their edges to the fixed layer collapsed into edges that point at
them. The root and the nodes of the fixed layer get their labels by default.
-}
buildLayerGraph : Layout -> Int -> (String -> Graph Int Int -> List EdgeObj) -> List String -> String -> LayerGraph
buildLayerGraph l rank edgesOf nodesWithRank root =
    let
        link v e result =
            let
                u =
                    if e.v == v then
                        e.w

                    else
                        e.v

                weight =
                    case Graph.edge u v result of
                        Just found ->
                            found.weight

                        Nothing ->
                            0
            in
            Graph.setEdge u v Nothing { weight = (edgeOf l.edges l.g e).weight + weight } result

        add v result =
            if (node l v).rank == rank then
                List.foldl (link v)
                    (Graph.setParent v (Maybe.withDefault root (Graph.parent v l.g)) (Graph.ensureNode v result))
                    (edgesOf v l.g)

            else
                result

        empty =
            Graph.empty { directed = True, multigraph = False, compound = True }
                (\v -> Maybe.withDefault -1 (Graph.node v l.g))
    in
    { root = root, g = List.foldl add empty nodesWithRank }


buildLayerGraphs : List Int -> (String -> Graph Int Int -> List EdgeObj) -> Layout -> ( List LayerGraph, Layout )
buildLayerGraphs ranks edgesOf l0 =
    let
        collect v byRank =
            let
                { rank } =
                    node l0 v
            in
            Dict.insert rank (v :: Maybe.withDefault [] (Dict.get rank byRank)) byRank

        nodesByRank =
            List.foldl collect Dict.empty (Graph.nodes l0.g)

        build rank ( built, l ) =
            let
                ( root, counter ) =
                    createRootNode l

                nodesWithRank =
                    List.reverse (Maybe.withDefault [] (Dict.get rank nodesByRank))
            in
            ( buildLayerGraph l rank edgesOf nodesWithRank root :: built
            , { g = l.g, nodes = l.nodes, edges = l.edges, label = l.label, counter = counter }
            )

        ( graphs, after ) =
            List.foldl build ( [], l0 ) ranks
    in
    ( List.reverse graphs, after )



-- ADD-SUBGRAPH-CONSTRAINTS.TS


type alias Constraining =
    { graph : ConstraintGraph, previous : Dict String String, rootPrevious : Maybe String }


addSubgraphConstraints : Graph Int Weight -> List String -> ConstraintGraph -> ConstraintGraph
addSubgraphConstraints g vs constraints =
    let
        climbFrom child state =
            case child of
                Nothing ->
                    state

                Just current ->
                    let
                        parent =
                            Graph.parent current g

                        ( previousChild, next ) =
                            case parent of
                                Just p ->
                                    ( Dict.get p state.previous
                                    , { graph = state.graph, previous = Dict.insert p current state.previous, rootPrevious = state.rootPrevious }
                                    )

                                Nothing ->
                                    ( state.rootPrevious
                                    , { graph = state.graph, previous = state.previous, rootPrevious = Just current }
                                    )
                    in
                    case previousChild of
                        Just previous ->
                            if previous == current then
                                climbFrom parent next

                            else
                                { next | graph = Graph.setEdge previous current Nothing () next.graph }

                        Nothing ->
                            climbFrom parent next
    in
    (List.foldl (\v -> climbFrom (Graph.parent v g))
        { graph = constraints, previous = Dict.empty, rootPrevious = Nothing }
        vs
    ).graph



-- INDEX.TS


sweepLayerGraphs : OldNodes -> List Constraint -> Array Edge -> List LayerGraph -> Bool -> Array Node -> Array Node
sweepLayerGraphs oldNodes constraints edges layerGraphs biasRight start =
    let
        sweep layer ( nodes, graph ) =
            let
                constrained =
                    List.foldl (\{ left, right } -> Graph.setEdge left right Nothing ()) graph constraints

                sorted =
                    sortSubgraph oldNodes edges nodes layer.g constrained biasRight layer.root
            in
            ( assignLayer layer.g sorted.vs nodes, addSubgraphConstraints layer.g sorted.vs constrained )
    in
    Tuple.first
        (List.foldl sweep
            ( start, Graph.empty { directed = True, multigraph = False, compound = False } (\_ -> ()) )
            layerGraphs
        )


assignLayer : Graph Int e -> List String -> Array Node -> Array Node
assignLayer g layer start =
    let
        assign v ( i, nodes ) =
            ( i + 1
            , case Graph.node v g of
                Just index ->
                    case Array.get index nodes of
                        Just n ->
                            Array.set index (setOrder i n) nodes

                        Nothing ->
                            nodes

                Nothing ->
                    nodes
            )
    in
    Tuple.second (List.foldl assign ( 0, start ) layer)


assignOrder : List (List String) -> Layout -> Layout
assignOrder layering l =
    { l | nodes = List.foldl (assignLayer l.g) l.nodes layering }


type alias Best =
    { layering : List (List String), crossings : Int }


run : List Constraint -> Layout -> Layout
run constraints l0 =
    let
        oldNodes =
            NoOldNodes

        maxRank =
            Util.maxRank l0

        ( downLayerGraphs, l1 ) =
            buildLayerGraphs (List.range 1 maxRank) Graph.inEdges l0

        ( upLayerGraphs, l2 ) =
            buildLayerGraphs (List.reverse (List.range 0 maxRank)) Graph.outEdges l1

        initial =
            initOrder oldNodes l2

        iterate i lastBest best l =
            if lastBest >= 4 then
                assignOrder best.layering l

            else
                let
                    swept =
                        { l
                            | nodes =
                                sweepLayerGraphs oldNodes
                                    constraints
                                    l.edges
                                    (if modBy 2 i == 1 then
                                        downLayerGraphs

                                     else
                                        upLayerGraphs
                                    )
                                    (modBy 4 i >= 2)
                                    l.nodes
                        }

                    layering =
                        Util.buildLayerMatrix swept

                    crossings =
                        crossCount swept layering
                in
                if crossings < best.crossings then
                    iterate (i + 1) 1 { layering = layering, crossings = crossings } swept

                else if crossings == best.crossings then
                    iterate (i + 1) (lastBest + 1) { layering = layering, crossings = crossings } swept

                else
                    iterate (i + 1) (lastBest + 1) best swept
    in
    iterate 0 0 { layering = initial, crossings = Util.maxInt } (assignOrder initial l2)
