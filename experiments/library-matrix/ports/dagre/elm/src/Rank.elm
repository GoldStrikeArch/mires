module Rank exposing (networkSimplex)

{-| rank/: the network simplex ranker (util.ts, feasible-tree.ts, network-simplex.ts). It threads the
node labels of the layout, whose ranks it sets, and the spanning tree.
-}

import Array exposing (Array)
import Graph exposing (EdgeObj, Graph)
import Label exposing (Edge, Layout, Node, edgeOf, nodeOf, setRank)
import Set exposing (Set)
import Util


type alias Weighted =
    { weight : Int, minlen : Int }


{-| The ranked graph shares the node labels of the layout graph; its edge labels never change.
-}
type alias Ranked =
    Graph Int Weighted


{-| Only the root of the tree has no `parent`.
-}
type alias TreeNode =
    { low : Int, lim : Int, parent : Maybe String }


{-| The labels of the tree sit in arrays, as those of the layout do. An edge label is its cut value.
-}
type alias Tree =
    { graph : Graph Int Int, nodes : Array TreeNode, cutvalues : Array Int }


rankOf : Array Node -> Ranked -> String -> Int
rankOf nodes g v =
    (nodeOf nodes g v).rank


writeRank : Ranked -> String -> Int -> Array Node -> Array Node
writeRank g v rank nodes =
    case Graph.node v g of
        Just index ->
            case Array.get index nodes of
                Just n ->
                    Array.set index (setRank rank n) nodes

                Nothing ->
                    nodes

        Nothing ->
            nodes


weightedOf : Ranked -> EdgeObj -> Weighted
weightedOf g e =
    Maybe.withDefault none (Graph.label e g)


none : Weighted
none =
    { weight = 0, minlen = 1 }


simplify : Array Edge -> Graph Int Int -> Ranked
simplify edges g =
    let
        copyNode v =
            Graph.setNode v (Maybe.withDefault -1 (Graph.node v g))

        merge e simplified =
            let
                simple =
                    Maybe.withDefault none (Graph.edge e.v e.w simplified)

                label =
                    edgeOf edges g e
            in
            Graph.setEdge e.v
                e.w
                Nothing
                { weight = simple.weight + label.weight, minlen = max simple.minlen label.minlen }
                simplified

        withNodes =
            List.foldl copyNode
                (Graph.empty { directed = True, multigraph = False, compound = False } (\_ -> -1))
                (Graph.nodes g)
    in
    List.foldl merge withNodes (Graph.edges g)


type alias Longest =
    { visited : Set String, nodes : Array Node }


longestPath : Ranked -> Array Node -> Array Node
longestPath g start =
    let
        dfs : String -> Longest -> ( Int, Longest )
        dfs v state =
            if Set.member v state.visited then
                ( rankOf state.nodes g v, state )

            else
                let
                    ( least, after ) =
                        List.foldl follow
                            ( Util.maxInt, { visited = Set.insert v state.visited, nodes = state.nodes } )
                            (Graph.outEdges v g)

                    rank =
                        if least == 2147483647 then
                            0

                        else
                            least
                in
                ( rank, { visited = after.visited, nodes = writeRank g v rank after.nodes } )

        follow : EdgeObj -> ( Int, Longest ) -> ( Int, Longest )
        follow e ( least, state ) =
            let
                ( rank, after ) =
                    dfs e.w state
            in
            ( min least (rank - (weightedOf g e).minlen), after )
    in
    (List.foldl (\v state -> Tuple.second (dfs v state)) { visited = Set.empty, nodes = start } (Graph.sources g)).nodes


slack : Array Node -> Ranked -> EdgeObj -> Int
slack nodes g e =
    rankOf nodes g e.w - rankOf nodes g e.v - (weightedOf g e).minlen


emptyTree : Tree
emptyTree =
    { graph = Graph.empty { directed = False, multigraph = False, compound = False } (\_ -> -1)
    , nodes = Array.empty
    , cutvalues = Array.empty
    }


addTreeNode : String -> Tree -> Tree
addTreeNode v tree =
    { graph = Graph.setNode v (Array.length tree.nodes) tree.graph
    , nodes = Array.push { low = 0, lim = 0, parent = Nothing } tree.nodes
    , cutvalues = tree.cutvalues
    }


addTreeEdge : String -> String -> Tree -> Tree
addTreeEdge v w tree =
    { graph = Graph.setEdge v w Nothing (Array.length tree.cutvalues) tree.graph
    , nodes = tree.nodes
    , cutvalues = Array.push 0 tree.cutvalues
    }


{-| Grows the tree with tight edges.
-}
tightTree : Ranked -> Array Node -> Tree -> Tree
tightTree g nodes start =
    let
        dfs : String -> Tree -> Tree
        dfs v tree =
            List.foldl (follow v) tree (Graph.nodeEdges v g)

        follow : String -> EdgeObj -> Tree -> Tree
        follow v e tree =
            let
                w =
                    if v == e.v then
                        e.w

                    else
                        e.v
            in
            if not (Graph.hasNode w tree.graph) && slack nodes g e == 0 then
                dfs w (addTreeEdge v w (addTreeNode w tree))

            else
                tree
    in
    List.foldl dfs start (Graph.nodes start.graph)


{-| The first edge of least slack with exactly one end in the tree.
-}
findMinSlackEdge : Ranked -> Array Node -> Tree -> Maybe EdgeObj
findMinSlackEdge g nodes tree =
    let
        step e ( least, found ) =
            if xor (Graph.hasNode e.v tree.graph) (Graph.hasNode e.w tree.graph) then
                let
                    current =
                        slack nodes g e
                in
                if current - least < 0 then
                    ( current, Just e )

                else
                    ( least, found )

            else
                ( least, found )
    in
    Tuple.second (List.foldl step ( Util.maxInt, Nothing ) (Graph.edges g))


shiftRanks : Ranked -> Int -> Tree -> Array Node -> Array Node
shiftRanks g delta tree start =
    List.foldl (\v nodes -> writeRank g v (rankOf nodes g v + delta) nodes) start (Graph.nodes tree.graph)


feasibleTree : Ranked -> Array Node -> ( Tree, Array Node )
feasibleTree g start =
    let
        grow tree nodes =
            let
                tight =
                    tightTree g nodes tree
            in
            if tight.graph.nodeCount >= g.nodeCount then
                ( tight, nodes )

            else
                case findMinSlackEdge g nodes tight of
                    Just e ->
                        let
                            delta =
                                if Graph.hasNode e.v tight.graph then
                                    slack nodes g e

                                else
                                    -(slack nodes g e)
                        in
                        grow tight (shiftRanks g delta tight nodes)

                    Nothing ->
                        ( tight, nodes )
    in
    case Graph.nodes g of
        first :: _ ->
            grow (addTreeNode first emptyTree) start

        [] ->
            ( emptyTree, start )


treeNode : Tree -> String -> TreeNode
treeNode tree v =
    case Graph.node v tree.graph of
        Just index ->
            Maybe.withDefault noTreeNode (Array.get index tree.nodes)

        Nothing ->
            noTreeNode


noTreeNode : TreeNode
noTreeNode =
    { low = 0, lim = 0, parent = Nothing }


type alias Numbering =
    { visited : Set String, lim : Int, nodes : Array TreeNode }


{-| Numbers the tree in postorder: `lim` is a node's number and `low` the least in its subtree.
-}
initLowLimValues : Tree -> Tree
initLowLimValues tree =
    let
        assign : Maybe String -> String -> Numbering -> Numbering
        assign parent v state =
            let
                visit w inner =
                    if Set.member w inner.visited then
                        inner

                    else
                        assign (Just v) w inner

                after =
                    List.foldl visit
                        { visited = Set.insert v state.visited, lim = state.lim, nodes = state.nodes }
                        (Graph.neighbors v tree.graph)
            in
            { visited = after.visited
            , lim = after.lim + 1
            , nodes =
                case Graph.node v tree.graph of
                    Just index ->
                        Array.set index { low = state.lim, lim = after.lim, parent = parent } after.nodes

                    Nothing ->
                        after.nodes
            }
    in
    case Graph.nodes tree.graph of
        first :: _ ->
            { graph = tree.graph
            , nodes = (assign Nothing first { visited = Set.empty, lim = 1, nodes = tree.nodes }).nodes
            , cutvalues = tree.cutvalues
            }

        [] ->
            tree


calcCutValue : Tree -> Ranked -> String -> String -> Int
calcCutValue tree g child parent =
    let
        tailEdge =
            Graph.edge child parent g

        childIsTail =
            case tailEdge of
                Just _ ->
                    True

                Nothing ->
                    False

        graphEdge =
            case tailEdge of
                Just label ->
                    label

                Nothing ->
                    Maybe.withDefault none (Graph.edge parent child g)

        -- A self edge is counted once, among the edges into the node.
        add isIn e cutValue =
            if not isIn && e.w == child then
                cutValue

            else
                let
                    isOutEdge =
                        e.v == child

                    other =
                        if isOutEdge then
                            e.w

                        else
                            e.v
                in
                if other == parent then
                    cutValue

                else
                    let
                        otherWeight =
                            (weightedOf g e).weight

                        otherCutValue =
                            case Graph.edge child other tree.graph of
                                Just index ->
                                    Maybe.withDefault 0 (Array.get index tree.cutvalues)

                                Nothing ->
                                    0
                    in
                    if xor isOutEdge childIsTail then
                        cutValue - otherWeight + otherCutValue

                    else
                        cutValue + otherWeight - otherCutValue

        withIns =
            List.foldl (add True) graphEdge.weight (Graph.inEdges child g)
    in
    List.foldl (add False) withIns (Graph.outEdges child g)


initCutValues : Ranked -> Tree -> Tree
initCutValues g start =
    let
        assign child tree =
            case (treeNode tree child).parent of
                Just parent ->
                    case Graph.edge child parent tree.graph of
                        Just index ->
                            { graph = tree.graph
                            , nodes = tree.nodes
                            , cutvalues = Array.set index (calcCutValue tree g child parent) tree.cutvalues
                            }

                        Nothing ->
                            tree

                Nothing ->
                    tree

        visited =
            Graph.postorder (Graph.nodes start.graph) start.graph
    in
    List.foldl assign start (List.take (List.length visited - 1) visited)


leaveEdge : Tree -> Maybe EdgeObj
leaveEdge tree =
    let
        isNegative e =
            case Graph.label e tree.graph of
                Just index ->
                    case Array.get index tree.cutvalues of
                        Just cutvalue ->
                            cutvalue < 0

                        Nothing ->
                            False

                Nothing ->
                    False
    in
    Graph.find isNegative (Graph.edges tree.graph)


isDescendant : TreeNode -> TreeNode -> Bool
isDescendant v root =
    root.low - v.lim <= 0 && v.lim - root.lim <= 0


enterEdge : Tree -> Ranked -> Array Node -> EdgeObj -> Maybe EdgeObj
enterEdge tree g nodes leaving =
    let
        forward =
            Graph.hasEdge leaving.v leaving.w g

        vLabel =
            treeNode tree
                (if forward then
                    leaving.v

                 else
                    leaving.w
                )

        wLabel =
            treeNode tree
                (if forward then
                    leaving.w

                 else
                    leaving.v
                )

        flip =
            vLabel.lim > wLabel.lim

        tailLabel =
            if flip then
                wLabel

            else
                vLabel

        isCandidate e =
            not (xor flip (isDescendant (treeNode tree e.v) tailLabel))
                && xor flip (isDescendant (treeNode tree e.w) tailLabel)

        closer e best =
            if slack nodes g e - slack nodes g best < 0 then
                e

            else
                best
    in
    case List.filter isCandidate (Graph.edges g) of
        first :: rest ->
            Just (List.foldl closer first rest)

        [] ->
            Nothing


updateRanks : Tree -> Ranked -> Array Node -> Array Node
updateRanks tree g start =
    let
        isRoot v =
            case (treeNode tree v).parent of
                Nothing ->
                    True

                Just _ ->
                    False

        place v nodes =
            case (treeNode tree v).parent of
                Just parent ->
                    let
                        delta =
                            case Graph.edge v parent g of
                                Just { minlen } ->
                                    -minlen

                                Nothing ->
                                    (Maybe.withDefault none (Graph.edge parent v g)).minlen
                    in
                    writeRank g v (rankOf nodes g parent + delta) nodes

                Nothing ->
                    nodes
    in
    case Graph.find isRoot (Graph.nodes tree.graph) of
        Just root ->
            List.foldl place start (List.drop 1 (Graph.preorder [ root ] tree.graph))

        Nothing ->
            start


exchangeEdges : Ranked -> EdgeObj -> EdgeObj -> Tree -> Tree
exchangeEdges g leaving entering tree =
    { graph = Graph.removeEdge leaving tree.graph, nodes = tree.nodes, cutvalues = tree.cutvalues }
        |> addTreeEdge entering.v entering.w
        |> initLowLimValues
        |> initCutValues g


improve : Ranked -> Tree -> Array Node -> Array Node
improve g tree nodes =
    case leaveEdge tree of
        Just leaving ->
            case enterEdge tree g nodes leaving of
                Just entering ->
                    let
                        exchanged =
                            exchangeEdges g leaving entering tree
                    in
                    improve g exchanged (updateRanks exchanged g nodes)

                Nothing ->
                    nodes

        Nothing ->
            nodes


{-| Ranks the nodes of a graph that shares the layout's labels.
-}
networkSimplex : Graph Int Int -> Layout -> Layout
networkSimplex flat l =
    let
        g =
            simplify l.edges flat

        ( tree, nodes ) =
            feasibleTree g (longestPath g l.nodes)
    in
    { l | nodes = improve g (initCutValues g (initLowLimValues tree)) nodes }
