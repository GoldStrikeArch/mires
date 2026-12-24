module Layout exposing (InputEdge, InputGraph, InputNode, Options, layout)

{-| layout.ts for flat graphs: copies the caller's graph, runs the passes and writes the result back.
A cluster is an error.
-}

import Acyclic
import Array exposing (Array)
import CoordinateSystem
import Dict exposing (Dict)
import Graph exposing (EdgeObj, Graph)
import Label
    exposing
        ( Dummy(..)
        , Edge
        , GraphLabel
        , Layout
        , Node
        , Point
        , RankAlign(..)
        , SelfEdge
        , Side(..)
        , edge
        , newEdge
        , newNode
        , noRank
        , node
        , updateEdge
        , updateNode
        )
import NestingGraph
import Normalize
import OrderedDict exposing (OrderedDict)
import Order
import Position
import Rank
import Set exposing (Set)
import Util


type alias InputNode =
    { width : Float, height : Float, x : Float, y : Float, rank : Int, order : Int }


type alias InputEdge =
    { weight : Int
    , minlen : Maybe Int
    , width : Maybe Float
    , height : Maybe Float
    , labelpos : Maybe Side
    , points : List Point
    , position : Maybe Point
    }


{-| Only the caller's graph holds these labels, so they are values and not indices. `previous` is the
last layout, which the original keeps in a weak map.
-}
type alias InputGraph =
    { graph : Graph InputNode InputEdge
    , rankdir : String
    , nodesep : Float
    , ranksep : Float
    , marginx : Float
    , marginy : Float
    , width : Float
    , height : Float
    , previous : Maybe Previous
    }


type alias Previous =
    { layout : Layout, rawNodes : OrderedDict Snapshot }


type alias Snapshot =
    { label : Node, edgeLabel : Maybe Edge, selfEdges : List { e : EdgeObj, label : Edge } }


{-| `edgesep`, `rankalign` and `align` keep dagre's defaults.
-}
type alias Options =
    { corePath : Maybe (List String), constraints : List Order.Constraint }


unlessClusters : Bool -> a -> Result String a
unlessClusters found value =
    if found then
        Err "clusters are not part of this port"

    else
        Ok value


setGraphLabel : GraphLabel -> Layout -> Layout
setGraphLabel label l =
    { g = l.g, nodes = l.nodes, edges = l.edges, label = label, counter = l.counter }


setGraph : Graph Int Int -> Layout -> Layout
setGraph g l =
    { g = g, nodes = l.nodes, edges = l.edges, label = l.label, counter = l.counter }


buildLayoutGraph : InputGraph -> Int -> Layout
buildLayoutGraph input counter =
    let
        addNode v l =
            case Graph.node v input.graph of
                Just { width, height } ->
                    let
                        added =
                            Label.addNode v (newNode width height) l
                    in
                    case Graph.parent v input.graph of
                        Just parent ->
                            setGraph (Graph.setParent v parent added.g) added

                        Nothing ->
                            added

                Nothing ->
                    l

        addEdge e l =
            case Graph.label e input.graph of
                Just given ->
                    let
                        label =
                            newEdge given.weight
                    in
                    Label.addEdge e.v
                        e.w
                        e.name
                        { label
                            | minlen = Maybe.withDefault label.minlen given.minlen
                            , width = Maybe.withDefault label.width given.width
                            , height = Maybe.withDefault label.height given.height
                            , labelpos = Maybe.withDefault label.labelpos given.labelpos
                        }
                        l

                Nothing ->
                    l

        empty =
            { g = Graph.empty { directed = True, multigraph = True, compound = True } (\_ -> -1)
            , nodes = Array.empty
            , edges = Array.empty
            , label =
                { rankdir = input.rankdir
                , rankalign = Middle
                , align = Nothing
                , nodesep = input.nodesep
                , edgesep = 20
                , ranksep = input.ranksep
                , marginx = input.marginx
                , marginy = input.marginy
                , dummyChains = []
                , nestingRoot = ""
                , nodeRankFactor = 1
                , width = 0
                , height = 0
                }
            , counter = counter
            }
    in
    List.foldl addEdge
        (List.foldl addNode empty (Graph.nodes input.graph))
        (Graph.edges input.graph)


makeSpaceForEdgeLabels : Layout -> Layout
makeSpaceForEdgeLabels l =
    let
        label =
            l.label

        isVertical =
            label.rankdir == "TB" || label.rankdir == "BT"

        widen e =
            case e.labelpos of
                Center ->
                    { e | minlen = e.minlen * 2 }

                _ ->
                    if isVertical then
                        { e | minlen = e.minlen * 2, width = e.width + e.labeloffset }

                    else
                        { e | minlen = e.minlen * 2, height = e.height + e.labeloffset }
    in
    List.foldl (\e -> updateEdge e widen)
        (setGraphLabel { label | ranksep = label.ranksep / 2 } l)
        (Graph.edges l.g)


{-| A node at the rank of each edge label, so that the rank is not removed as empty.
-}
injectEdgeLabelProxies : Layout -> Layout
injectEdgeLabelProxies start =
    let
        inject e l =
            let
                label =
                    edge l e
            in
            if label.width /= 0 && label.height /= 0 then
                let
                    vRank =
                        (node l e.v).rank

                    wRank =
                        (node l e.w).rank

                    proxy =
                        newNode 0 0
                in
                Tuple.second
                    (Util.addDummyNode ProxyDummy
                        { proxy | rank = (wRank - vRank) // 2 + vRank, e = Just e }
                        "_ep"
                        l
                    )

            else
                l
    in
    List.foldl inject start (Graph.edges start.g)


assignRankMinMax : Layout -> Result String Layout
assignRankMinMax l =
    unlessClusters (List.any (\v -> (node l v).borderTop /= Nothing) (Graph.nodes l.g)) l


removeEdgeLabelProxies : Layout -> Layout
removeEdgeLabelProxies start =
    let
        remove v l =
            let
                n =
                    node l v
            in
            case ( n.dummy, n.e ) of
                ( ProxyDummy, Just e ) ->
                    let
                        ranked =
                            updateEdge e (\label -> { label | labelRank = Just n.rank }) l
                    in
                    setGraph (Graph.removeNode v ranked.g) ranked

                _ ->
                    l
    in
    List.foldl remove start (Graph.nodes start.g)


type alias Interval =
    { low : Int, lim : Int }


{-| parent-dummy-chains.ts. The walk only finds clusters to put the dummies in; a flat graph has none,
so every path is empty.
-}
parentDummyChains : Layout -> Result String Layout
parentDummyChains l =
    let
        number : String -> ( Int, Dict String Interval ) -> ( Int, Dict String Interval )
        number v ( low, before ) =
            let
                ( lim, numbers ) =
                    List.foldl number ( low, before ) (Graph.children v l.g)
            in
            ( lim + 1, Dict.insert v { low = low, lim = lim } numbers )

        ( _, postorder ) =
            List.foldl number ( 0, Dict.empty ) (Graph.children Graph.root l.g)

        intervalOf v =
            Maybe.withDefault { low = 0, lim = 0 } (Dict.get v postorder)

        findPath v w =
            let
                vNumbers =
                    intervalOf v

                wNumbers =
                    intervalOf w

                low =
                    min vNumbers.low wNumbers.low

                lim =
                    max vNumbers.lim wNumbers.lim

                climb u path =
                    let
                        parent =
                            Graph.parent u l.g
                    in
                    case parent of
                        Just p ->
                            let
                                numbers =
                                    intervalOf p
                            in
                            if numbers.low > low || lim > numbers.lim then
                                climb p (parent :: path)

                            else
                                ( parent, parent :: path )

                        Nothing ->
                            ( parent, parent :: path )

                ( common, vPath ) =
                    climb v []

                descend u path =
                    let
                        parent =
                            Graph.parent u l.g
                    in
                    if parent == common then
                        path

                    else
                        case parent of
                            Just p ->
                                descend p (parent :: path)

                            Nothing ->
                                parent :: path
            in
            List.reverse vPath ++ descend w []

        entersCluster path w v =
            if v == w then
                False

            else
                let
                    n =
                        node l v
                in
                if List.any (\parent -> parent /= Nothing && n.rank /= -2147483648) path then
                    True

                else
                    case Graph.successors v l.g of
                        next :: _ ->
                            entersCluster path w next

                        [] ->
                            False

        chainEntersCluster first =
            case (node l first).edgeObj of
                Just { v, w } ->
                    entersCluster (findPath v w) w first

                Nothing ->
                    False
    in
    unlessClusters (List.any chainEntersCluster l.label.dummyChains) l


addBorderSegments : Layout -> Result String Layout
addBorderSegments l =
    let
        isCluster v =
            let
                { minRank } =
                    node l v
            in
            List.any isCluster (Graph.children v l.g) || minRank /= Nothing
    in
    unlessClusters (List.any isCluster (Graph.children Graph.root l.g)) l


removeSelfEdges : Layout -> Layout
removeSelfEdges start =
    let
        remove e l =
            if e.v == e.w then
                let
                    selfEdge =
                        { e = e, label = Maybe.withDefault -1 (Graph.label e l.g) }

                    moved =
                        updateNode e.v (\n -> { n | selfEdges = n.selfEdges ++ [ selfEdge ] }) l
                in
                setGraph (Graph.removeEdge e moved.g) moved

            else
                l
    in
    List.foldl remove start (Graph.edges start.g)


{-| The points of a self edge around (x, y).
-}
selfEdgePoints : Float -> Float -> Float -> Float -> List Point
selfEdgePoints x y dx dy =
    [ { x = x + dx, y = y - dy }
    , { x = x + dx, y = y - dy }
    , { x = x, y = y }
    , { x = x - dx, y = y + dy }
    , { x = x - dx, y = y + dy }
    , { x = x, y = y }
    , { x = x, y = y }
    ]


changeEdgeAt : Int -> (Edge -> Edge) -> Layout -> Layout
changeEdgeAt index change l =
    case Array.get index l.edges of
        Just label ->
            { g = l.g, nodes = l.nodes, edges = Array.set index (change label) l.edges, label = l.label, counter = l.counter }

        Nothing ->
            l


{-| Gives the edge the points unless it has seven already.
-}
ensureSelfEdgePoints : (() -> List Point) -> Edge -> Edge
ensureSelfEdgePoints points label =
    if List.length label.points == 7 then
        label

    else
        { label | points = points () }


insertSelfEdges : Layout -> Layout
insertSelfEdges start =
    let
        insertLayer layer l =
            Tuple.second (List.foldl insertNode ( 0, l ) layer)

        -- The place counts the nodes of the layer and the dummies between them.
        insertNode v ( place, l ) =
            let
                n =
                    node l v

                rank =
                    if n.rank == -2147483648 then
                        0

                    else
                        n.rank

                ( next, inserted ) =
                    List.foldl (insertSelfEdge rank) ( place + 1, l ) n.selfEdges
            in
            ( next, updateNode v (\old -> { old | rank = rank, order = place, selfEdges = [] }) inserted )

        insertSelfEdge rank { e, label } ( place, l ) =
            let
                { width, height } =
                    Maybe.withDefault (newEdge 0) (Array.get label l.edges)

                dummy =
                    newNode width height

                ( _, added ) =
                    Util.addDummyNode SelfDummy
                        { dummy | rank = rank, order = place, e = Just e, edgeLabel = label }
                        "_se"
                        l
            in
            ( place + 1, changeEdgeAt label (ensureSelfEdgePoints (\_ -> selfEdgePoints 0 0 0 10)) added )
    in
    List.foldl insertLayer start (Util.buildLayerMatrix start)


positionSelfEdges : Layout -> Layout
positionSelfEdges start =
    let
        valid x default =
            if isNaN x || isInfinite x then
                default

            else
                x

        position v l =
            let
                n =
                    node l v
            in
            case ( n.dummy, n.e ) of
                ( SelfDummy, Just e ) ->
                    let
                        self =
                            node l e.v

                        x =
                            valid n.x (valid self.x 0)

                        y =
                            valid n.y (valid self.y 0)

                        dx =
                            valid self.width 0 / 2

                        dy =
                            valid self.height 0 / 2

                        placed =
                            changeEdgeAt n.edgeLabel
                                (\label -> { label | points = selfEdgePoints x y dx dy, position = Just { x = x, y = y } })
                                l
                    in
                    setGraph (Graph.removeNode v (Graph.setEdge e.v e.w e.name n.edgeLabel placed.g)) placed

                _ ->
                    List.foldl
                        (\{ label } ->
                            changeEdgeAt label
                                (ensureSelfEdgePoints
                                    (\_ -> selfEdgePoints (valid n.x 0) (valid n.y 0) (valid n.width 0 / 2) (valid n.height 0 / 2))
                                )
                        )
                        l
                        n.selfEdges
    in
    List.foldl position start (Graph.nodes start.g)


{-| The deep copy that a later dynamic layout would read, `JSON.parse(JSON.stringify(nodes))` in the
original. An Elm value cannot change, so keeping `l.nodes` would do; the copy is made all the same.
-}
snapshot : Layout -> OrderedDict Snapshot
snapshot l =
    let
        copyEdgeObj : EdgeObj -> EdgeObj
        copyEdgeObj { v, w, name } =
            { v = v, w = w, name = name }

        copyPoint : Point -> Point
        copyPoint { x, y } =
            { x = x, y = y }

        copyEdge : Edge -> Edge
        copyEdge label =
            { label | points = List.map copyPoint label.points, position = Maybe.map copyPoint label.position }

        copySelfEdge { e, label } =
            { e = copyEdgeObj e, label = copyEdge (Maybe.withDefault (newEdge 0) (Array.get label l.edges)) }

        copy v =
            let
                n =
                    node l v
            in
            OrderedDict.insert v
                { label = { n | edgeObj = Maybe.map copyEdgeObj n.edgeObj, e = Maybe.map copyEdgeObj n.e }
                , edgeLabel = Maybe.map copyEdge (Array.get n.edgeLabel l.edges)
                , selfEdges = List.map copySelfEdge n.selfEdges
                }
    in
    List.foldl copy OrderedDict.empty (Graph.nodes l.g)


removeBorderNodes : Layout -> Result String Layout
removeBorderNodes l =
    let
        remove v current =
            if (node current v).dummy == BorderDummy then
                setGraph (Graph.removeNode v current.g) current

            else
                current
    in
    unlessClusters (List.any (\v -> not (List.isEmpty (Graph.children v l.g))) (Graph.nodes l.g))
        (List.foldl remove l (Graph.nodes l.g))


fixupEdgeLabelCoords : Layout -> Layout
fixupEdgeLabelCoords l =
    let
        fix label =
            case label.position of
                Just { x, y } ->
                    let
                        width =
                            label.width - label.labeloffset
                    in
                    case label.labelpos of
                        Left ->
                            { label | width = width, position = Just { x = x - (width / 2 + label.labeloffset), y = y } }

                        Right ->
                            { label | width = width, position = Just { x = x + (width / 2 + label.labeloffset), y = y } }

                        Center ->
                            label

                Nothing ->
                    label
    in
    List.foldl (\e -> updateEdge e fix) l (Graph.edges l.g)


type alias Extent =
    { minX : Float, maxX : Float, minY : Float, maxY : Float }


{-| Moves the drawing to the margins and measures it.
-}
translateGraph : Layout -> Layout
translateGraph l =
    let
        lesser a b =
            if a - b < 0 then
                a

            else
                b

        greater a b =
            if a - b > 0 then
                a

            else
                b

        extend x y width height extent =
            { minX = lesser extent.minX (x - width / 2)
            , maxX = greater extent.maxX (x + width / 2)
            , minY = lesser extent.minY (y - height / 2)
            , maxY = greater extent.maxY (y + height / 2)
            }

        extendNode v =
            let
                n =
                    node l v
            in
            extend n.x n.y n.width n.height

        extendEdge e extent =
            let
                label =
                    edge l e
            in
            case label.position of
                Just { x, y } ->
                    extend x y label.width label.height extent

                Nothing ->
                    extent

        nodes =
            Graph.nodes l.g

        edges =
            Graph.edges l.g

        whole =
            List.foldl extendEdge
                (List.foldl extendNode { minX = 1 / 0, maxX = 0, minY = 1 / 0, maxY = 0 } nodes)
                edges

        graphLabel =
            l.label

        minX =
            whole.minX - graphLabel.marginx

        minY =
            whole.minY - graphLabel.marginy

        move : Point -> Point
        move { x, y } =
            { x = x - minX, y = y - minY }

        moveNode n =
            { n | x = n.x - minX, y = n.y - minY }

        moveEdge label =
            { label | points = List.map move label.points, position = Maybe.map move label.position }
    in
    List.foldl (\e -> updateEdge e moveEdge)
        (List.foldl (\v -> updateNode v moveNode) l nodes)
        edges
        |> setGraphLabel
            { graphLabel
                | width = whole.maxX - minX + graphLabel.marginx
                , height = whole.maxY - minY + graphLabel.marginy
            }


assignNodeIntersects : Layout -> Layout
assignNodeIntersects start =
    let
        assign e l =
            if e.v == e.w then
                l

            else
                let
                    nodeV =
                        node l e.v

                    nodeW =
                        node l e.w

                    connect label =
                        { label
                            | points =
                                case label.points of
                                    first :: _ ->
                                        Util.intersectRect nodeV first
                                            :: closeWith nodeW first label.points

                                    [] ->
                                        [ Util.intersectRect nodeV { x = nodeW.x, y = nodeW.y }
                                        , Util.intersectRect nodeW { x = nodeV.x, y = nodeV.y }
                                        ]
                        }
                in
                updateEdge e connect l

        -- The points and the place where the line from the last one enters the node.
        closeWith nodeW last points =
            points ++ [ Util.intersectRect nodeW (List.foldl (\point _ -> point) last points) ]
    in
    List.foldl assign start (Graph.edges start.g)


reversePointsForReversedEdges : Layout -> Layout
reversePointsForReversedEdges start =
    let
        reverse e l =
            if (edge l e).reversed then
                updateEdge e (\label -> { label | points = List.reverse label.points }) l

            else
                l
    in
    List.foldl reverse start (Graph.edges start.g)


runLayout : Options -> Layout -> Result String Previous
runLayout { corePath, constraints } start =
    let
        finish rawNodes l =
            { layout =
                l
                    |> Normalize.undo
                    |> fixupEdgeLabelCoords
                    |> CoordinateSystem.undo
                    |> translateGraph
                    |> assignNodeIntersects
                    |> reversePointsForReversedEdges
                    |> Acyclic.undo
            , rawNodes = rawNodes
            }

        keepSnapshot l =
            Result.map (finish (snapshot l)) (removeBorderNodes l)
    in
    start
        |> makeSpaceForEdgeLabels
        |> removeSelfEdges
        |> Acyclic.run
        |> NestingGraph.run
        |> Result.map
            ((\l -> Rank.networkSimplex (Util.asNonCompoundGraph l) l)
                >> injectEdgeLabelProxies
                >> Util.removeEmptyRanks
                >> NestingGraph.cleanup
                >> Util.normalizeRanks
            )
        |> Result.andThen assignRankMinMax
        |> Result.map (removeEdgeLabelProxies >> Normalize.run)
        |> Result.andThen parentDummyChains
        |> Result.andThen addBorderSegments
        |> Result.map (Order.run constraints >> insertSelfEdges >> CoordinateSystem.adjust)
        |> Result.andThen (Position.run corePath)
        |> Result.andThen (positionSelfEdges >> keepSnapshot)


updateInputGraph : InputGraph -> Previous -> Result String InputGraph
updateInputGraph input previous =
    let
        l =
            previous.layout

        updateInputNode v graph =
            case Graph.node v graph of
                Just { width, height } ->
                    let
                        { x, y, rank, order } =
                            node l v
                    in
                    Graph.setNode v { width = width, height = height, x = x, y = y, rank = rank, order = order } graph

                Nothing ->
                    graph

        updateInputEdge e graph =
            case Graph.label e graph of
                Just given ->
                    let
                        { points, position } =
                            edge l e
                    in
                    Graph.setEdge e.v
                        e.w
                        e.name
                        { weight = given.weight
                        , minlen = given.minlen
                        , width = given.width
                        , height = given.height
                        , labelpos = given.labelpos
                        , points = points
                        , position = position
                        }
                        graph

                Nothing ->
                    graph

        nodes =
            Graph.nodes input.graph
    in
    unlessClusters (List.any (\v -> not (List.isEmpty (Graph.children v l.g))) nodes)
        { input
            | graph =
                List.foldl updateInputEdge
                    (List.foldl updateInputNode input.graph nodes)
                    (Graph.edges input.graph)
            , width = l.label.width
            , height = l.label.height
            , previous = Just previous
        }


{-| `recursiveClusterLayout` without clusters: no edge is set aside. Takes the counter of generated
names and returns it.
-}
layout : Options -> InputGraph -> Int -> Result String ( InputGraph, Int )
layout options input counter =
    let
        clusters =
            List.filter (\v -> not (List.isEmpty (Graph.children v input.graph))) (Graph.nodes input.graph)

        isolated : Set String
        isolated =
            Set.empty

        isSetAside e =
            Set.member e.v isolated || Set.member e.w isolated
    in
    unlessClusters (not (List.isEmpty clusters) || List.any isSetAside (Graph.edges input.graph)) ()
        |> Result.andThen (\_ -> runLayout options (buildLayoutGraph input counter))
        |> Result.andThen
            (\previous ->
                Result.map (\updated -> ( updated, previous.layout.counter )) (updateInputGraph input previous)
            )
