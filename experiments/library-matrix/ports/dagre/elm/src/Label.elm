module Label exposing
    ( Dummy(..)
    , Edge
    , GraphLabel
    , Layout
    , Node
    , Point
    , RankAlign(..)
    , SelfEdge
    , Side(..)
    , addEdge
    , addNode
    , edge
    , edgeOf
    , isDummy
    , newEdge
    , newNode
    , noRank
    , node
    , nodeOf
    , setOrder
    , setRank
    , updateEdge
    , updateNode
    )

{-| The labels of the layout graph and the state that the passes thread.

The original's labels are objects that several graphs share and change in place. Here every label sits
once in an array of the layout, and the graphs hold its index. Reading a label is a graph lookup and an
`Array.get`; changing it is an `Array.set` of a new record, which every graph sees.

-}

import Array exposing (Array)
import Graph exposing (EdgeObj, Graph)


type alias Point =
    { x : Float, y : Float }


type Side
    = Left
    | Center
    | Right


type alias Edge =
    { minlen : Int
    , weight : Int
    , width : Float
    , height : Float
    , labeloffset : Float
    , labelpos : Side
    , position : Maybe Point
    , points : List Point
    , labelRank : Maybe Int
    , nestingEdge : Bool
    , reversed : Bool
    , forwardName : Maybe String
    }


type Dummy
    = NotDummy
    | RootDummy
    | EdgeDummy
    | LabelDummy
    | BorderDummy
    | ProxyDummy
    | SelfDummy


{-| `x` and `y` are NaN and `rank` is `noRank` until they are set. `edgeLabel` is an index. `e` belongs
to edge proxies and self edge dummies, `edgeObj` to the dummies of long edges. No node of a flat graph
gets `borderTop`, `minRank` or `borderType`; the passes still test them.
-}
type alias Node =
    { width : Float
    , height : Float
    , rank : Int
    , order : Int
    , x : Float
    , y : Float
    , dummy : Dummy
    , labelpos : Maybe Side
    , edgeLabel : Int
    , edgeObj : Maybe EdgeObj
    , e : Maybe EdgeObj
    , selfEdges : List SelfEdge
    , borderTop : Maybe String
    , minRank : Maybe Int
    , borderType : Maybe Side
    }


{-| `label` is an index.
-}
type alias SelfEdge =
    { e : EdgeObj, label : Int }


type RankAlign
    = Top
    | Middle
    | Bottom


type alias GraphLabel =
    { rankdir : String
    , rankalign : RankAlign
    , align : Maybe String
    , nodesep : Float
    , edgesep : Float
    , ranksep : Float
    , marginx : Float
    , marginy : Float
    , dummyChains : List String
    , nestingRoot : String
    , nodeRankFactor : Int
    , width : Float
    , height : Float
    }


{-| `counter` is the module's counter for generated names.
-}
type alias Layout =
    { g : Graph Int Int
    , nodes : Array Node
    , edges : Array Edge
    , label : GraphLabel
    , counter : Int
    }


noRank : Int
noRank =
    -2147483648


newNode : Float -> Float -> Node
newNode width height =
    { width = width
    , height = height
    , rank = noRank
    , order = 0
    , x = 0 / 0
    , y = 0 / 0
    , dummy = NotDummy
    , labelpos = Nothing
    , edgeLabel = -1
    , edgeObj = Nothing
    , e = Nothing
    , selfEdges = []
    , borderTop = Nothing
    , minRank = Nothing
    , borderType = Nothing
    }


newEdge : Int -> Edge
newEdge weight =
    { minlen = 1
    , weight = weight
    , width = 0
    , height = 0
    , labeloffset = 10
    , labelpos = Right
    , position = Nothing
    , points = []
    , labelRank = Nothing
    , nestingEdge = False
    , reversed = False
    , forwardName = Nothing
    }


{-| Stand for the labels of nodes and edges that a graph does not have.
-}
noNode : Node
noNode =
    newNode 0 0


noEdge : Edge
noEdge =
    newEdge 0


isDummy : Node -> Bool
isDummy n =
    case n.dummy of
        NotDummy ->
            False

        _ ->
            True



-- READING


{-| The label of a node in any graph that shares the array.
-}
nodeOf : Array Node -> Graph Int e -> String -> Node
nodeOf store g v =
    case Graph.node v g of
        Just index ->
            case Array.get index store of
                Just n ->
                    n

                Nothing ->
                    noNode

        Nothing ->
            noNode


edgeOf : Array Edge -> Graph n Int -> EdgeObj -> Edge
edgeOf store g e =
    case Graph.label e g of
        Just index ->
            case Array.get index store of
                Just found ->
                    found

                Nothing ->
                    noEdge

        Nothing ->
            noEdge


node : Layout -> String -> Node
node l v =
    nodeOf l.nodes l.g v


edge : Layout -> EdgeObj -> Edge
edge l e =
    edgeOf l.edges l.g e



-- CHANGING


updateNode : String -> (Node -> Node) -> Layout -> Layout
updateNode v change l =
    case Graph.node v l.g of
        Just index ->
            case Array.get index l.nodes of
                Just n ->
                    { g = l.g, nodes = Array.set index (change n) l.nodes, edges = l.edges, label = l.label, counter = l.counter }

                Nothing ->
                    l

        Nothing ->
            l


updateEdge : EdgeObj -> (Edge -> Edge) -> Layout -> Layout
updateEdge e change l =
    case Graph.label e l.g of
        Just index ->
            case Array.get index l.edges of
                Just found ->
                    { g = l.g, nodes = l.nodes, edges = Array.set index (change found) l.edges, label = l.label, counter = l.counter }

                Nothing ->
                    l

        Nothing ->
            l


addNode : String -> Node -> Layout -> Layout
addNode v n l =
    { g = Graph.setNode v (Array.length l.nodes) l.g
    , nodes = Array.push n l.nodes
    , edges = l.edges
    , label = l.label
    , counter = l.counter
    }


addEdge : String -> String -> Maybe String -> Edge -> Layout -> Layout
addEdge v w name e l =
    { g = Graph.setEdge v w name (Array.length l.edges) l.g
    , nodes = l.nodes
    , edges = Array.push e l.edges
    , label = l.label
    , counter = l.counter
    }


{-| The ranker sets ranks and the sweeps set orders all the time, so these two copies are written out:
`{ n | rank = rank }` copies the fields in a generic loop.
-}
setRank : Int -> Node -> Node
setRank rank n =
    { width = n.width
    , height = n.height
    , rank = rank
    , order = n.order
    , x = n.x
    , y = n.y
    , dummy = n.dummy
    , labelpos = n.labelpos
    , edgeLabel = n.edgeLabel
    , edgeObj = n.edgeObj
    , e = n.e
    , selfEdges = n.selfEdges
    , borderTop = n.borderTop
    , minRank = n.minRank
    , borderType = n.borderType
    }


setOrder : Int -> Node -> Node
setOrder order n =
    { width = n.width
    , height = n.height
    , rank = n.rank
    , order = order
    , x = n.x
    , y = n.y
    , dummy = n.dummy
    , labelpos = n.labelpos
    , edgeLabel = n.edgeLabel
    , edgeObj = n.edgeObj
    , e = n.e
    , selfEdges = n.selfEdges
    , borderTop = n.borderTop
    , minRank = n.minRank
    , borderType = n.borderType
    }
