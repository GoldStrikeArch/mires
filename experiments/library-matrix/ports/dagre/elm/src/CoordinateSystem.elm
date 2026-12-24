module CoordinateSystem exposing (adjust, undo)

{-| coordinate-system.ts: the layout runs top to bottom; other directions swap or mirror.
-}

import Graph
import Label exposing (Edge, Layout, Node, Point, updateEdge, updateNode)


changeAll : (Node -> Node) -> (Edge -> Edge) -> Layout -> Layout
changeAll changeNode changeEdge l =
    List.foldl (\e -> updateEdge e changeEdge)
        (List.foldl (\v -> updateNode v changeNode) l (Graph.nodes l.g))
        (Graph.edges l.g)


changePoints : (Point -> Point) -> Edge -> Edge
changePoints change label =
    { label | points = List.map change label.points, position = Maybe.map change label.position }


swapWidthHeight : Layout -> Layout
swapWidthHeight =
    changeAll
        (\n -> { n | width = n.height, height = n.width })
        (\label -> { label | width = label.height, height = label.width })


reverseY : Layout -> Layout
reverseY =
    changeAll
        (\n -> { n | y = -n.y })
        (changePoints (\{ x, y } -> { x = x, y = -y }))


swapXY : Layout -> Layout
swapXY =
    changeAll
        (\n -> { n | x = n.y, y = n.x })
        (changePoints (\{ x, y } -> { x = y, y = x }))


adjust : Layout -> Layout
adjust l =
    case String.toLower l.label.rankdir of
        "lr" ->
            swapWidthHeight l

        "rl" ->
            swapWidthHeight l

        _ ->
            l


undo : Layout -> Layout
undo l =
    case String.toLower l.label.rankdir of
        "bt" ->
            reverseY l

        "lr" ->
            swapWidthHeight (swapXY l)

        "rl" ->
            swapWidthHeight (swapXY (reverseY l))

        _ ->
            l
