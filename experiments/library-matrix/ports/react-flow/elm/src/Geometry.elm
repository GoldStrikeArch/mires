module Geometry exposing
    ( EdgePosition
    , clampPosition
    , getBezierPath
    , getEdgePosition
    , getElevatedEdgeZIndex
    , getNodeDimensions
    , getNodePositionWithOrigin
    , getNodesInside
    , infiniteExtent
    , isEdgeVisible
    , nodeHasDimensions
    )

{-| utils/general.ts, utils/graph.ts and utils/edges/\*.ts of @xyflow/system.
-}

import Model exposing (..)


type alias Rect =
    { x : Float, y : Float, width : Float, height : Float }


type alias Box =
    { x : Float, y : Float, x2 : Float, y2 : Float }



-- Basics.max and Basics.min go through the generic comparison; a difference against a literal does not.


max : Float -> Float -> Float
max a b =
    if a - b > 0 then
        a

    else
        b


min : Float -> Float -> Float
min a b =
    if a - b < 0 then
        a

    else
        b


infinity : Float
infinity =
    1 / 0


infiniteExtent : CoordinateExtent
infiniteExtent =
    { minX = -infinity, minY = -infinity, maxX = infinity, maxY = infinity }


clamp : Float -> Float -> Float -> Float
clamp value low high =
    min (max value low) high


clampPosition : XY -> CoordinateExtent -> Dimensions -> XY
clampPosition position extent size =
    { x = clamp position.x extent.minX (extent.maxX - size.width)
    , y = clamp position.y extent.minY (extent.maxY - size.height)
    }


{-| The measured size, else the one the user set, else the initial one.
-}
firstSize : Maybe Float -> Maybe Float -> Maybe Float -> Float
firstSize measured set initial =
    case measured of
        Just size ->
            size

        Nothing ->
            case set of
                Just size ->
                    size

                Nothing ->
                    case initial of
                        Just size ->
                            size

                        Nothing ->
                            0


nodeWidth : InternalNode -> Float
nodeWidth node =
    firstSize node.measured.width node.width node.initialWidth


nodeHeight : InternalNode -> Float
nodeHeight node =
    firstSize node.measured.height node.height node.initialHeight


getNodeDimensions : Measured -> { node | width : Maybe Float, height : Maybe Float, initialWidth : Maybe Float, initialHeight : Maybe Float } -> Dimensions
getNodeDimensions measured node =
    { width = firstSize measured.width node.width node.initialWidth
    , height = firstSize measured.height node.height node.initialHeight
    }


known : Maybe Float -> Maybe Float -> Maybe Float -> Bool
known measured set initial =
    case measured of
        Just _ ->
            True

        Nothing ->
            case set of
                Just _ ->
                    True

                Nothing ->
                    case initial of
                        Just _ ->
                            True

                        Nothing ->
                            False


nodeHasDimensions : Measured -> { node | width : Maybe Float, height : Maybe Float, initialWidth : Maybe Float, initialHeight : Maybe Float } -> Bool
nodeHasDimensions measured node =
    known measured.width node.width node.initialWidth
        && known measured.height node.height node.initialHeight


getNodePositionWithOrigin : Node -> Dimensions -> XY -> XY
getNodePositionWithOrigin node size nodeOrigin =
    let
        origin =
            Maybe.withDefault nodeOrigin node.origin

        offsetX =
            size.width * origin.x

        offsetY =
            size.height * origin.y
    in
    { x = node.position.x - offsetX, y = node.position.y - offsetY }


getBoundsOfBoxes : Box -> Box -> Box
getBoundsOfBoxes a b =
    { x = min a.x b.x, y = min a.y b.y, x2 = max a.x2 b.x2, y2 = max a.y2 b.y2 }


boxToRect : Box -> Rect
boxToRect box =
    { x = box.x, y = box.y, width = box.x2 - box.x, height = box.y2 - box.y }


nodeToBox : InternalNode -> Box
nodeToBox node =
    let
        position =
            node.internals.positionAbsolute
    in
    { x = position.x, y = position.y, x2 = position.x + nodeWidth node, y2 = position.y + nodeHeight node }


getOverlappingArea : Rect -> Rect -> Float
getOverlappingArea a b =
    let
        xOverlap =
            max 0 (min (a.x + a.width) (b.x + b.width) - max a.x b.x)

        yOverlap =
            max 0 (min (a.y + a.height) (b.y + b.height) - max a.y b.y)
    in
    toFloat (ceiling (xOverlap * yOverlap))


{-| The pane in flow coordinates.
-}
viewRect : Viewport -> Rect
viewRect { transform, width, height } =
    { x = -transform.x / transform.zoom
    , y = -transform.y / transform.zoom
    , width = width / transform.zoom
    , height = height / transform.zoom
    }


{-| The ids of the nodes that are at least partly in the pane, in the lookup's order.
-}
getNodesInside : Viewport -> List InternalNode -> List InternalNode
getNodesInside viewport nodes =
    getNodesInsideHelp (viewRect viewport) nodes []


getNodesInsideHelp : Rect -> List InternalNode -> List InternalNode -> List InternalNode
getNodesInsideHelp pane nodes visible =
    case nodes of
        [] ->
            List.reverse visible

        node :: rest ->
            getNodesInsideHelp pane
                rest
                (if Maybe.withDefault False node.hidden then
                    visible

                 else
                    let
                        position =
                            node.internals.positionAbsolute

                        width =
                            nodeWidth node

                        height =
                            nodeHeight node

                        overlappingArea =
                            getOverlappingArea pane { x = position.x, y = position.y, width = width, height = height }

                        area =
                            width * height

                        forceInitialRender =
                            case node.internals.handleBounds of
                                Nothing ->
                                    True

                                Just _ ->
                                    False
                    in
                    if forceInitialRender || overlappingArea > 0 || overlappingArea - area >= 0 || Maybe.withDefault False node.dragging then
                        node :: visible

                    else
                        visible
                )


isEdgeVisible : InternalNode -> InternalNode -> Viewport -> Bool
isEdgeVisible sourceNode targetNode viewport =
    let
        box =
            getBoundsOfBoxes (nodeToBox sourceNode) (nodeToBox targetNode)

        edgeBox =
            { x = box.x
            , y = box.y
            , x2 =
                if box.x - box.x2 == 0 then
                    box.x2 + 1

                else
                    box.x2
            , y2 =
                if box.y - box.y2 == 0 then
                    box.y2 + 1

                else
                    box.y2
            }
    in
    getOverlappingArea (viewRect viewport) (boxToRect edgeBox) > 0


getElevatedEdgeZIndex : Edge -> InternalNode -> InternalNode -> Bool -> ZIndexMode -> Float
getElevatedEdgeZIndex edge sourceNode targetNode elevateOnSelect zIndexMode =
    let
        zIndex =
            Maybe.withDefault 0 edge.zIndex

        raised node =
            if node.parentId /= Nothing || (elevateOnSelect && Maybe.withDefault False node.selected) then
                node.internals.z

            else
                0

        edgeZ =
            if elevateOnSelect && Maybe.withDefault False edge.selected then
                zIndex + 1000

            else
                zIndex
    in
    case zIndexMode of
        Manual ->
            zIndex

        _ ->
            edgeZ + max (raised sourceNode) (raised targetNode)


type alias EdgePosition =
    { sourceX : Float
    , sourceY : Float
    , targetX : Float
    , targetY : Float
    , sourcePosition : Position
    , targetPosition : Position
    }


isNodeInitialized : InternalNode -> Bool
isNodeInitialized node =
    let
        nonZero size =
            case size of
                Just length ->
                    length /= 0

                Nothing ->
                    False

        hasHandles =
            case ( node.internals.handleBounds, node.handles ) of
                ( Just _, _ ) ->
                    True

                ( Nothing, Just (_ :: _) ) ->
                    True

                _ ->
                    False
    in
    hasHandles && (nonZero node.measured.width || nonZero node.width || nonZero node.initialWidth)


getHandle : List HandleBound -> Maybe String -> Maybe HandleBound
getHandle bounds handleId =
    case handleId of
        Nothing ->
            List.head bounds

        Just "" ->
            List.head bounds

        Just _ ->
            List.head (List.filter (\bound -> bound.id == handleId) bounds)


getHandlePosition : InternalNode -> HandleBound -> XY
getHandlePosition node handle =
    let
        x =
            handle.x + node.internals.positionAbsolute.x

        y =
            handle.y + node.internals.positionAbsolute.y
    in
    case handle.position of
        Top ->
            { x = x + handle.width / 2, y = y }

        Right ->
            { x = x + handle.width, y = y + handle.height / 2 }

        Bottom ->
            { x = x + handle.width / 2, y = y + handle.height }

        Left ->
            { x = x, y = y + handle.height / 2 }


getEdgePosition : InternalNode -> InternalNode -> Maybe String -> Maybe String -> ConnectionMode -> Maybe EdgePosition
getEdgePosition sourceNode targetNode sourceHandleId targetHandleId connectionMode =
    if not (isNodeInitialized sourceNode) || not (isNodeInitialized targetNode) then
        Nothing

    else
        let
            bounds node =
                Maybe.withDefault { source = [], target = [] } node.internals.handleBounds

            targetBounds =
                case connectionMode of
                    Strict ->
                        (bounds targetNode).target

                    Loose ->
                        (bounds targetNode).target ++ (bounds targetNode).source
        in
        case ( getHandle (bounds sourceNode).source sourceHandleId, getHandle targetBounds targetHandleId ) of
            ( Just sourceHandle, Just targetHandle ) ->
                let
                    source =
                        getHandlePosition sourceNode sourceHandle

                    target =
                        getHandlePosition targetNode targetHandle
                in
                Just
                    { sourceX = source.x
                    , sourceY = source.y
                    , targetX = target.x
                    , targetY = target.y
                    , sourcePosition = sourceHandle.position
                    , targetPosition = targetHandle.position
                    }

            _ ->
                Nothing


calculateControlOffset : Float -> Float -> Float
calculateControlOffset distance curvature =
    if distance >= 0 then
        0.5 * distance

    else
        curvature * 25 * sqrt -distance


getControlWithCurvature : Position -> Float -> Float -> Float -> Float -> Float -> XY
getControlWithCurvature position x1 y1 x2 y2 curvature =
    case position of
        Left ->
            { x = x1 - calculateControlOffset (x1 - x2) curvature, y = y1 }

        Right ->
            { x = x1 + calculateControlOffset (x2 - x1) curvature, y = y1 }

        Top ->
            { x = x1, y = y1 - calculateControlOffset (y1 - y2) curvature }

        Bottom ->
            { x = x1, y = y1 + calculateControlOffset (y2 - y1) curvature }


type alias BezierPath =
    { path : String, labelX : Float, labelY : Float, offsetX : Float, offsetY : Float }


getBezierPath : EdgePosition -> Float -> BezierPath
getBezierPath { sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition } curvature =
    let
        source =
            getControlWithCurvature sourcePosition sourceX sourceY targetX targetY curvature

        target =
            getControlWithCurvature targetPosition targetX targetY sourceX sourceY curvature

        centerX =
            sourceX * 0.125 + source.x * 0.375 + target.x * 0.375 + targetX * 0.125

        centerY =
            sourceY * 0.125 + source.y * 0.375 + target.y * 0.375 + targetY * 0.125

        point x y =
            String.fromFloat x ++ "," ++ String.fromFloat y
    in
    { path =
        "M"
            ++ point sourceX sourceY
            ++ " C"
            ++ point source.x source.y
            ++ " "
            ++ point target.x target.y
            ++ " "
            ++ point targetX targetY
    , labelX = centerX
    , labelY = centerY
    , offsetX = abs (centerX - sourceX)
    , offsetY = abs (centerY - sourceY)
    }
