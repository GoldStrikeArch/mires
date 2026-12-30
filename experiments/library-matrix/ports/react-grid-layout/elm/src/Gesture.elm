module Gesture exposing
    ( Gesture
    , Grip
    , ItemView
    , MouseDown
    , Press
    , SizeLimits
    , Step
    , constrainResize
    , drag
    , idle
    , pixelSize
    , pressKey
    , rectOf
    , resize
    , startDrag
    , startResize
    , startsDrag
    , stopDrag
    , stopResize
    )

{-| react/components/GridItem with react-draggable's DraggableCore and react-resizable's Resizable:
what they keep in refs between the pointer events of a drag or a resize.
-}

import Constraints exposing (applyPosition, applySize)
import Grid exposing (Effect, Grid)
import Model exposing (..)
import Numbers exposing (clamped, infinity)
import Positions exposing (cellAt, draggedRect, itemSize, resizeInDirection, restingRect, roundedRect, scaleOf, sizeOf)


type Gesture
    = Idle
    | Dragging Dragged
    | Resizing Resized


idle : Gesture
idle =
    Idle


{-| `last` is the point of the previous event, in the coordinates of the offset parent.
-}
type alias Dragged =
    { last : Point, position : Point, pending : Maybe Pending }


{-| A press that has not travelled far enough to be a drag.
-}
type alias Pending =
    { start : Point, moved : Point }


{-| `slack` is what the size limits have held back so far, `size` the size after the previous event,
and `wanted` the one before the grid's constraints.
-}
type alias Resized =
    { last : Point, node : Point, slack : Point, size : Extent, rect : Rect, wanted : GridSize }


{-| The props that the item was rendered with.
-}
type alias ItemView =
    { i : String, x : Float, y : Float, w : Float, h : Float, limits : Limits, isBounded : Bool }


{-| `isCancelled` is true on an element that a drag may not start from.
-}
type alias MouseDown =
    { button : Int, ctrlKey : Bool, isDisabled : Bool, isCancelled : Bool }


type alias Press =
    { client : Point, point : Point, node : Point, parent : Point, scroll : Point, border : Point }


{-| How small and how large the item can be drawn.
-}
type alias SizeLimits =
    { smallest : Extent, largest : Extent }


{-| Where the pointer and the corner of the handle are.
-}
type alias Grip =
    { point : Point, node : Point, limits : SizeLimits }


type alias Step =
    { gesture : Gesture, grid : Grid, effects : List Effect, paint : Maybe Rect }


still : Gesture -> Grid -> Step
still gesture grid =
    { gesture = gesture, grid = grid, effects = [], paint = Nothing }


startsDrag : MouseDown -> Bool
startsDrag { button, ctrlKey, isDisabled, isCancelled } =
    button == 0 && not (ctrlKey || isDisabled || isCancelled)


geometryOf : Grid -> Geometry
geometryOf { settings, props } =
    { cols = props.cols
    , margin = settings.margin
    , maxRows = settings.maxRows
    , rowHeight = settings.rowHeight
    , containerWidth = props.width
    , containerPadding = settings.containerPadding
    , direction = settings.direction
    }


{-| Where an item is drawn. Another item can have the same `i`: only the one that a gesture moves
follows it.
-}
rectOf : { isDragging : Bool, isResizing : Bool } -> ItemView -> Gesture -> Grid -> Rect
rectOf { isDragging, isResizing } item gesture grid =
    let
        geometry =
            geometryOf grid
    in
    case ( gesture, isDragging, isResizing ) of
        ( Dragging { position, pending }, True, _ ) ->
            if pending == Nothing then
                draggedRect geometry position item.w item.h

            else
                restingRect geometry item

        ( Resizing { rect }, _, True ) ->
            roundedRect rect

        _ ->
            restingRect geometry item


constrainedCell : ItemView -> Point -> Grid -> Cell
constrainedCell view at grid =
    let
        geometry =
            geometryOf grid

        cell =
            cellAt geometry at view.w
    in
    case Grid.renderedItem view.i grid of
        Just item ->
            applyPosition grid.settings.constraints item { geometry = geometry, containerHeight = 0 } cell

        Nothing ->
            cell


startDrag : ItemView -> Press -> Grid -> Step
startDrag view { client, point, node, parent, scroll, border } grid =
    let
        { strategy, dragThreshold } =
            grid.settings

        scale =
            scaleOf strategy

        from =
            Positions.dragStart strategy client node

        position =
            { left = from.left - parent.left / scale + scroll.left - border.left
            , top = from.top - parent.top / scale + scroll.top - border.top
            }
    in
    if dragThreshold > 0 then
        still (Dragging { last = point, position = position, pending = Just { start = client, moved = Point 0 0 } }) grid

    else
        let
            ( next, effects ) =
                Grid.startDrag view.i (constrainedCell view position grid) grid
        in
        { gesture = Dragging { last = point, position = position, pending = Nothing }
        , grid = next
        , effects = effects
        , paint = Nothing
        }


drag : ItemView -> { client : Point, point : Point, parentHeight : Float } -> Gesture -> Grid -> Step
drag view { client, point, parentHeight } gesture grid =
    case gesture of
        Dragging dragged ->
            let
                delta =
                    Point (point.left - dragged.last.left) (point.top - dragged.last.top)

                next =
                    { dragged | last = point }
            in
            case dragged.pending of
                Just { start, moved } ->
                    let
                        total =
                            Point (moved.left + delta.left) (moved.top + delta.top)
                    in
                    if distance start client < grid.settings.dragThreshold then
                        still (Dragging { next | pending = Just { start = start, moved = total } }) grid

                    else
                        let
                            { left, top } =
                                restingRect (geometryOf grid) view

                            position =
                                Point left top

                            ( started, effects ) =
                                Grid.startDrag view.i (constrainedCell view position grid) grid

                            step =
                                dragTo view parentHeight { next | position = position, pending = Nothing } total started
                        in
                        { step | effects = effects ++ step.effects }

                Nothing ->
                    dragTo view parentHeight next delta grid

        _ ->
            still gesture grid


distance : Point -> Point -> Float
distance a b =
    sqrt ((b.left - a.left) ^ 2 + (b.top - a.top) ^ 2)


dragTo : ItemView -> Float -> Dragged -> Point -> Grid -> Step
dragTo view parentHeight dragged delta grid =
    let
        geometry =
            geometryOf grid

        size =
            itemSize geometry view.w view.h

        wanted =
            Point (dragged.position.left + delta.left) (dragged.position.top + delta.top)

        position =
            if view.isBounded then
                { left = clamped wanted.left 0 (geometry.containerWidth - size.width)
                , top = clamped wanted.top 0 (parentHeight - size.height)
                }

            else
                wanted

        ( next, effects ) =
            Grid.drag view.i (constrainedCell view position grid) grid
    in
    { gesture = Dragging { dragged | position = position }
    , grid = next
    , effects = effects
    , paint = Just (draggedRect geometry position view.w view.h)
    }


stopDrag : ItemView -> Gesture -> Grid -> Step
stopDrag view gesture grid =
    case gesture of
        Dragging { position, pending } ->
            if pending /= Nothing then
                still Idle grid

            else
                let
                    ( next, effects ) =
                        Grid.stopDrag view.i (constrainedCell view position grid) grid
                in
                { gesture = Idle, grid = next, effects = effects, paint = Nothing }

        _ ->
            still gesture grid



-- Resizing. The host measures the container between `resize` and `constrainResize`, because the item
-- is painted first.


startResize : ItemView -> Handle -> Extent -> Grip -> Grid -> Gesture
startResize view handle size { point, node, limits } grid =
    let
        ( limited, slack ) =
            limitSize limits (Point 0 0) size
    in
    { last = point, node = node, slack = slack, size = limited, rect = Rect 0 0 0 0, wanted = GridSize 0 0 }
        |> place view handle grid
        |> Resizing


{-| Follows the pointer, or gives nothing when the size stays the same.
-}
resize : ItemView -> Handle -> Grip -> Gesture -> Grid -> ( Gesture, Maybe Rect )
resize view handle grip gesture grid =
    case gesture of
        Resizing resized ->
            let
                next =
                    follow handle grip grid resized
            in
            if next.size == resized.size then
                ( Resizing next, Nothing )

            else
                let
                    placed =
                        place view handle grid next
                in
                ( Resizing placed, Just (roundedRect placed.rect) )

        _ ->
            ( gesture, Nothing )


follow : Handle -> Grip -> Grid -> Resized -> Resized
follow handle { point, node, limits } grid resized =
    let
        scale =
            scaleOf grid.settings.strategy

        delta =
            sizeDelta handle point node resized

        ( size, slack ) =
            limitSize limits
                resized.slack
                { width = resized.size.width + delta.left / scale, height = resized.size.height + delta.top / scale }
    in
    { resized | last = point, node = node, slack = slack, size = size }


{-| How much a handle grows the item. West and north handles move with the item, and that counts.
-}
sizeDelta : Handle -> Point -> Point -> Resized -> Point
sizeDelta handle point node resized =
    let
        x =
            point.left - resized.last.left

        y =
            point.top - resized.last.top
    in
    { left =
        if isWest handle then
            -(x + (node.left - resized.node.left))

        else if isEast handle then
            x

        else
            0
    , top =
        if isNorth handle then
            -(y + (node.top - resized.node.top))

        else if isSouth handle then
            y

        else
            0
    }


pixelSize : GridSize -> Grid -> Extent
pixelSize { w, h } grid =
    itemSize (geometryOf grid) w h


limitSize : SizeLimits -> Point -> Extent -> ( Extent, Point )
limitSize { smallest, largest } slack size =
    let
        width =
            min largest.width (max smallest.width (size.width + slack.left))

        height =
            min largest.height (max smallest.height (size.height + slack.top))
    in
    ( { width = width, height = height }
    , { left = slack.left + (size.width - width), top = slack.top + (size.height - height) }
    )


place : ItemView -> Handle -> Grid -> Resized -> Resized
place view handle grid resized =
    let
        geometry =
            geometryOf grid

        rect =
            resizeInDirection handle (restingRect geometry view) resized.size geometry.containerWidth
    in
    { resized | rect = rect, wanted = sizeOf geometry rect }


logical : Grid -> Handle -> Handle
logical grid handle =
    if grid.settings.direction == Rtl then
        mirrored handle

    else
        handle


{-| The size in grid units after the constraints, some of which look at the height of the container.
-}
constrainedSize : ItemView -> Handle -> Float -> Grid -> GridSize -> GridSize
constrainedSize view handle containerHeight grid size =
    case Grid.renderedItem view.i grid of
        Just item ->
            applySize grid.settings.constraints
                item
                (logical grid handle)
                { geometry = geometryOf grid, containerHeight = containerHeight }
                size

        Nothing ->
            size


constrainResize : ItemView -> Handle -> { isStart : Bool, containerHeight : Float } -> Gesture -> Grid -> Step
constrainResize view handle { isStart, containerHeight } gesture grid =
    case gesture of
        Resizing { wanted } ->
            let
                size =
                    constrainedSize view handle containerHeight grid wanted

                ( next, effects ) =
                    if isStart then
                        Grid.startResize { isKeyPress = False } view.i size grid

                    else
                        Grid.resize view.i size (logical grid handle) grid
            in
            { gesture = gesture, grid = next, effects = effects, paint = Nothing }

        _ ->
            still gesture grid


{-| The size after the last move stands, wherever the pointer is now.
-}
stopResize : ItemView -> Handle -> Float -> Grip -> Gesture -> Grid -> Step
stopResize view handle containerHeight grip gesture grid =
    case gesture of
        Resizing resized ->
            let
                released =
                    follow handle grip grid resized

                { wanted } =
                    place view handle grid { released | size = resized.size }

                ( next, effects ) =
                    Grid.stopResize view.i (constrainedSize view handle containerHeight grid wanted) grid
            in
            { gesture = Idle, grid = next, effects = effects, paint = Nothing }

        _ ->
            still gesture grid


{-| An arrow key resizes by one unit. Gives nothing for other keys.
-}
pressKey : ItemView -> Handle -> { key : String, containerHeight : Float } -> Grid -> Maybe ( Grid, List Effect )
pressKey view handle { key, containerHeight } grid =
    let
        { limits, w, h } =
            view

        ( dw, dh ) =
            keyDelta key handle

        size =
            constrainedSize view
                handle
                containerHeight
                grid
                { w = clamped (w + dw) (Maybe.withDefault 1 limits.minW) (Maybe.withDefault infinity limits.maxW)
                , h = clamped (h + dh) (Maybe.withDefault 1 limits.minH) (Maybe.withDefault infinity limits.maxH)
                }
    in
    if dw == 0 && dh == 0 then
        Nothing

    else if size.w == w && size.h == h then
        Just ( grid, [] )

    else
        let
            ( started, startEffects ) =
                Grid.startResize { isKeyPress = True } view.i { w = w, h = h } grid

            ( resized, resizeEffects ) =
                Grid.resize view.i size (logical grid handle) started

            ( stopped, stopEffects ) =
                Grid.stopResize view.i size resized
        in
        Just ( stopped, startEffects ++ resizeEffects ++ stopEffects )


keyDelta : String -> Handle -> ( Float, Float )
keyDelta key handle =
    let
        horizontal =
            if isEast handle then
                1

            else if isWest handle then
                -1

            else
                0

        vertical =
            if isSouth handle then
                1

            else if isNorth handle then
                -1

            else
                0
    in
    case key of
        "ArrowRight" ->
            ( horizontal, 0 )

        "ArrowLeft" ->
            ( -horizontal, 0 )

        "ArrowDown" ->
            ( 0, vertical )

        "ArrowUp" ->
            ( 0, -vertical )

        _ ->
            ( 0, 0 )
