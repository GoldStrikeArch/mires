module Graph exposing
    ( EdgeObj
    , Graph
    , Kind
    , children
    , edge
    , edges
    , empty
    , ensureNode
    , find
    , hasEdge
    , hasNode
    , inEdges
    , label
    , neighbors
    , node
    , nodeEdges
    , nodes
    , outEdges
    , parent
    , postorder
    , predecessors
    , preorder
    , removeEdge
    , removeNode
    , root
    , setEdge
    , setNode
    , setParent
    , sources
    , successors
    )

{-| The `Graph` of @dagrejs/graphlib: a directed or undirected multigraph whose nodes and edges are
keyed by strings, with labels `n` for nodes and `e` for edges. The maps that the original iterates are
`OrderedDict`s; those that it only looks things up in are `Dict`s.

A label that the original changes in place is an index into a store outside the graph, so that several
graphs can share it (see `Label`).

-}

import Dict exposing (Dict)
import OrderedDict exposing (OrderedDict)
import Set exposing (Set)


type alias EdgeObj =
    { v : String, w : String, name : Maybe String }


{-| Only compound graphs have a hierarchy; `root` stands for "no parent".
-}
type alias Hierarchy =
    { parents : Dict String String, children : Dict String (OrderedDict ()) }


type alias Graph n e =
    { directed : Bool
    , multigraph : Bool
    , defaultNodeLabel : String -> n
    , hierarchy : Maybe Hierarchy
    , nodes : OrderedDict n
    , ins : Dict String (OrderedDict EdgeObj)
    , preds : Dict String (OrderedDict Int)
    , outs : Dict String (OrderedDict EdgeObj)
    , sucs : Dict String (OrderedDict Int)
    , edgeObjs : OrderedDict EdgeObj
    , edgeLabels : Dict String e
    , nodeCount : Int
    , edgeCount : Int
    }


type alias Kind =
    { directed : Bool, multigraph : Bool, compound : Bool }


root : String
root =
    "\u{0000}"


empty : Kind -> (String -> n) -> Graph n e
empty kind defaultNodeLabel =
    { directed = kind.directed
    , multigraph = kind.multigraph
    , defaultNodeLabel = defaultNodeLabel
    , hierarchy =
        if kind.compound then
            Just { parents = Dict.empty, children = Dict.singleton root OrderedDict.empty }

        else
            Nothing
    , nodes = OrderedDict.empty
    , ins = Dict.empty
    , preds = Dict.empty
    , outs = Dict.empty
    , sucs = Dict.empty
    , edgeObjs = OrderedDict.empty
    , edgeLabels = Dict.empty
    , nodeCount = 0
    , edgeCount = 0
    }



-- NODES


nodes : Graph n e -> List String
nodes g =
    OrderedDict.keys g.nodes


hasNode : String -> Graph n e -> Bool
hasNode v g =
    OrderedDict.member v g.nodes


node : String -> Graph n e -> Maybe n
node v g =
    OrderedDict.get v g.nodes


addNode : String -> n -> Graph n e -> Graph n e
addNode v value g =
    { directed = g.directed
    , multigraph = g.multigraph
    , defaultNodeLabel = g.defaultNodeLabel
    , hierarchy =
        case g.hierarchy of
            Just h ->
                Just
                    { parents = Dict.insert v root h.parents
                    , children =
                        updateAt root (OrderedDict.insert v ()) (Dict.insert v OrderedDict.empty h.children)
                    }

            Nothing ->
                Nothing
    , nodes = OrderedDict.insert v value g.nodes
    , ins = Dict.insert v OrderedDict.empty g.ins
    , preds = Dict.insert v OrderedDict.empty g.preds
    , outs = Dict.insert v OrderedDict.empty g.outs
    , sucs = Dict.insert v OrderedDict.empty g.sucs
    , edgeObjs = g.edgeObjs
    , edgeLabels = g.edgeLabels
    , nodeCount = g.nodeCount + 1
    , edgeCount = g.edgeCount
    }


setNode : String -> n -> Graph n e -> Graph n e
setNode v value g =
    if hasNode v g then
        { g | nodes = OrderedDict.insert v value g.nodes }

    else
        addNode v value g


{-| `setNode` without a label.
-}
ensureNode : String -> Graph n e -> Graph n e
ensureNode v g =
    if hasNode v g then
        g

    else
        addNode v (g.defaultNodeLabel v) g


{-| Changes the inner dictionary of a node.
-}
updateAt : String -> (OrderedDict a -> OrderedDict a) -> Dict String (OrderedDict a) -> Dict String (OrderedDict a)
updateAt v change dict =
    Dict.insert v (change (at v dict)) dict


at : String -> Dict String (OrderedDict a) -> OrderedDict a
at v dict =
    case Dict.get v dict of
        Just inner ->
            inner

        Nothing ->
            OrderedDict.empty



-- HIERARCHY


parent : String -> Graph n e -> Maybe String
parent v g =
    case g.hierarchy of
        Just h ->
            case Dict.get v h.parents of
                Just p ->
                    if p == "\u{0000}" then
                        Nothing

                    else
                        Just p

                Nothing ->
                    Nothing

        Nothing ->
            Nothing


children : String -> Graph n e -> List String
children v g =
    case g.hierarchy of
        Just h ->
            OrderedDict.keys (at v h.children)

        Nothing ->
            if v == "\u{0000}" then
                nodes g

            else
                []


removeFromParent : String -> Hierarchy -> Dict String (OrderedDict ())
removeFromParent v h =
    case Dict.get v h.parents of
        Just p ->
            updateAt p (OrderedDict.remove v) h.children

        Nothing ->
            h.children


{-| `setParent`; the parent is `root` when it is removed. A parent below the node would make a cycle
and is ignored.
-}
setParent : String -> String -> Graph n e -> Graph n e
setParent v p g =
    if p /= "\u{0000}" && isAncestor v p g then
        g

    else
        let
            ready =
                ensureNode v
                    (if p == "\u{0000}" then
                        g

                     else
                        ensureNode p g
                    )
        in
        case ready.hierarchy of
            Just h ->
                { ready
                    | hierarchy =
                        Just
                            { parents = Dict.insert v p h.parents
                            , children = updateAt p (OrderedDict.insert v ()) (removeFromParent v h)
                            }
                }

            Nothing ->
                ready


isAncestor : String -> String -> Graph n e -> Bool
isAncestor v below g =
    if v == below then
        True

    else
        case parent below g of
            Just next ->
                isAncestor v next g

            Nothing ->
                False



-- EDGES


join : String -> String -> Maybe String -> String
join v w name =
    v
        ++ "\u{0001}"
        ++ w
        ++ "\u{0001}"
        ++ (case name of
                Just given ->
                    given

                Nothing ->
                    "\u{0000}"
           )


edgeId : Bool -> String -> String -> Maybe String -> String
edgeId directed v w name =
    if not directed && v > w then
        join w v name

    else
        join v w name


edges : Graph n e -> List EdgeObj
edges g =
    OrderedDict.values g.edgeObjs


{-| The label of an edge object.
-}
label : EdgeObj -> Graph n e -> Maybe e
label e g =
    Dict.get (edgeId g.directed e.v e.w e.name) g.edgeLabels


{-| `edge(v, w)`
-}
edge : String -> String -> Graph n e -> Maybe e
edge v w g =
    Dict.get (edgeId g.directed v w Nothing) g.edgeLabels


hasEdge : String -> String -> Graph n e -> Bool
hasEdge v w g =
    Dict.member (edgeId g.directed v w Nothing) g.edgeLabels


increment : String -> OrderedDict Int -> OrderedDict Int
increment key counts =
    case OrderedDict.get key counts of
        Just count ->
            OrderedDict.insert key (count + 1) counts

        Nothing ->
            OrderedDict.insert key 1 counts


decrement : String -> OrderedDict Int -> OrderedDict Int
decrement key counts =
    case OrderedDict.get key counts of
        Just count ->
            if count == 1 then
                OrderedDict.remove key counts

            else
                OrderedDict.insert key (count - 1) counts

        Nothing ->
            counts


setEdge : String -> String -> Maybe String -> e -> Graph n e -> Graph n e
setEdge v0 w0 name value g0 =
    let
        id =
            edgeId g0.directed v0 w0 name
    in
    if Dict.member id g0.edgeLabels then
        { g0 | edgeLabels = Dict.insert id value g0.edgeLabels }

    else
        let
            g =
                ensureNode w0 (ensureNode v0 g0)

            e =
                if not g.directed && v0 > w0 then
                    { v = w0, w = v0, name = name }

                else
                    { v = v0, w = w0, name = name }
        in
        { directed = g.directed
        , multigraph = g.multigraph
        , defaultNodeLabel = g.defaultNodeLabel
        , hierarchy = g.hierarchy
        , nodes = g.nodes
        , ins = updateAt e.w (OrderedDict.insert id e) g.ins
        , preds = updateAt e.w (increment e.v) g.preds
        , outs = updateAt e.v (OrderedDict.insert id e) g.outs
        , sucs = updateAt e.v (increment e.w) g.sucs
        , edgeObjs = OrderedDict.insert id e g.edgeObjs
        , edgeLabels = Dict.insert id value g.edgeLabels
        , nodeCount = g.nodeCount
        , edgeCount = g.edgeCount + 1
        }


removeEdge : EdgeObj -> Graph n e -> Graph n e
removeEdge { v, w, name } g =
    removeEdgeById (edgeId g.directed v w name) g


removeEdgeById : String -> Graph n e -> Graph n e
removeEdgeById id g =
    case OrderedDict.get id g.edgeObjs of
        Just e ->
            { directed = g.directed
            , multigraph = g.multigraph
            , defaultNodeLabel = g.defaultNodeLabel
            , hierarchy = g.hierarchy
            , nodes = g.nodes
            , ins = updateAt e.w (OrderedDict.remove id) g.ins
            , preds = updateAt e.w (decrement e.v) g.preds
            , outs = updateAt e.v (OrderedDict.remove id) g.outs
            , sucs = updateAt e.v (decrement e.w) g.sucs
            , edgeObjs = OrderedDict.remove id g.edgeObjs
            , edgeLabels = Dict.remove id g.edgeLabels
            , nodeCount = g.nodeCount
            , edgeCount = g.edgeCount - 1
            }

        Nothing ->
            g


removeNode : String -> Graph n e -> Graph n e
removeNode v g0 =
    if hasNode v g0 then
        let
            withoutHierarchy =
                case g0.hierarchy of
                    Just h ->
                        let
                            detached =
                                List.foldl (\child g -> setParent child root g)
                                    { g0 | hierarchy = Just { parents = Dict.remove v h.parents, children = removeFromParent v h } }
                                    (OrderedDict.keys (at v h.children))
                        in
                        { detached
                            | hierarchy =
                                Maybe.map
                                    (\rest -> { parents = rest.parents, children = Dict.remove v rest.children })
                                    detached.hierarchy
                        }

                    Nothing ->
                        g0

            withoutIns =
                List.foldl removeEdge withoutHierarchy (inEdges v withoutHierarchy)

            g1 =
                List.foldl removeEdge withoutIns (outEdges v withoutIns)
        in
        { g1
            | nodes = OrderedDict.remove v g1.nodes
            , ins = Dict.remove v g1.ins
            , preds = Dict.remove v g1.preds
            , outs = Dict.remove v g1.outs
            , sucs = Dict.remove v g1.sucs
            , nodeCount = g1.nodeCount - 1
        }

    else
        g0



-- NEIGHBOURHOOD


inEdges : String -> Graph n e -> List EdgeObj
inEdges v g =
    OrderedDict.values (at v g.ins)


outEdges : String -> Graph n e -> List EdgeObj
outEdges v g =
    OrderedDict.values (at v g.outs)


{-| The edges into the node, then those out of it; a self edge counts once.
-}
nodeEdges : String -> Graph n e -> List EdgeObj
nodeEdges v g =
    let
        ins =
            at v g.ins
    in
    OrderedDict.values
        (OrderedDict.foldl OrderedDict.insert ins (at v g.outs))


predecessors : String -> Graph n e -> List String
predecessors v g =
    OrderedDict.keys (at v g.preds)


successors : String -> Graph n e -> List String
successors v g =
    OrderedDict.keys (at v g.sucs)


neighbors : String -> Graph n e -> List String
neighbors v g =
    let
        preds =
            at v g.preds
    in
    OrderedDict.keys
        (OrderedDict.foldl (\w _ all -> OrderedDict.insert w 0 all) preds (at v g.sucs))


sources : Graph n e -> List String
sources g =
    List.filter (\v -> List.isEmpty (inEdges v g)) (nodes g)


{-| The first element that passes the test.
-}
find : (a -> Bool) -> List a -> Maybe a
find test list =
    case list of
        [] ->
            Nothing

        first :: rest ->
            if test first then
                Just first

            else
                find test rest



-- WALKS


type alias Frame =
    { at : String, remaining : List String }


type alias Walk =
    { visited : Set String, stack : List Frame, result : List String }


{-| The depth-first walk of alg/reduce: from each root in turn, with an explicit stack.
-}
walk : Bool -> List String -> Graph n e -> List String
walk isPreorder roots g =
    let
        enter : String -> List Frame -> Walk -> Walk
        enter v below state =
            { visited = Set.insert v state.visited
            , stack =
                { at = v
                , remaining =
                    if g.directed then
                        successors v g

                    else
                        neighbors v g
                }
                    :: below
            , result =
                if isPreorder then
                    v :: state.result

                else
                    state.result
            }

        run : Walk -> Walk
        run state =
            case state.stack of
                [] ->
                    state

                frame :: below ->
                    case frame.remaining of
                        [] ->
                            run
                                { visited = state.visited
                                , stack = below
                                , result =
                                    if isPreorder then
                                        state.result

                                    else
                                        frame.at :: state.result
                                }

                        w :: rest ->
                            let
                                advanced =
                                    { at = frame.at, remaining = rest } :: below
                            in
                            if Set.member w state.visited then
                                run { visited = state.visited, stack = advanced, result = state.result }

                            else
                                run (enter w advanced state)

        from : String -> Walk -> Walk
        from v state =
            if hasNode v g && not (Set.member v state.visited) then
                run (enter v [] state)

            else
                state
    in
    List.reverse (List.foldl from { visited = Set.empty, stack = [], result = [] } roots).result


preorder : List String -> Graph n e -> List String
preorder =
    walk True


postorder : List String -> Graph n e -> List String
postorder =
    walk False
