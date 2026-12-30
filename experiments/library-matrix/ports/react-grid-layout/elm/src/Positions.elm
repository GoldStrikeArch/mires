module Positions exposing
    ( Strategy(..)
    , cellAt
    , colWidth
    , columnWidth
    , dragStart
    , draggedRect
    , itemSize
    , restingRect
    , resizeInDirection
    , roundedRect
    , scaleOf
    , sizeOf
    , style
    , unitsToPixels
    )

{-| core/calculate and core/position: between grid units and pixels.
-}

import Model exposing (..)
import Numbers exposing (isFinite)


columnWidth : Float -> Float -> Float -> Float -> Float
columnWidth cols containerWidth margin padding =
    (containerWidth - margin * (cols - 1) - padding * 2) / cols


colWidth : Geometry -> Float
colWidth geometry =
    columnWidth geometry.cols geometry.containerWidth geometry.margin.x geometry.containerPadding.x


rounded : Float -> Float
rounded value =
    toFloat (round value)


unitsToPixels : Float -> Float -> Float -> Float
unitsToPixels units unitSize margin =
    if isFinite units then
        rounded (unitSize * units + max 0 (units - 1) * margin)

    else
        units


itemSize : Geometry -> Float -> Float -> Extent
itemSize geometry w h =
    { width = unitsToPixels w (colWidth geometry) geometry.margin.x
    , height = unitsToPixels h geometry.rowHeight geometry.margin.y
    }


{-| Where an item is while nothing moves it.
-}
restingRect : Geometry -> { a | x : Float, y : Float, w : Float, h : Float } -> Rect
restingRect geometry { x, y, w, h } =
    let
        { margin, containerPadding, rowHeight } =
            geometry

        unitWidth =
            colWidth geometry

        left =
            rounded ((unitWidth + margin.x) * x + containerPadding.x)

        top =
            rounded ((rowHeight + margin.y) * y + containerPadding.y)

        width =
            span { units = x, start = left, length = w, unitSize = unitWidth, margin = margin.x, padding = containerPadding.x }

        height =
            span { units = y, start = top, length = h, unitSize = rowHeight, margin = margin.y, padding = containerPadding.y }
    in
    { left =
        if geometry.direction == Rtl then
            rounded geometry.containerWidth - left - width

        else
            left
    , top = top
    , width = width
    , height = height
    }


{-| A gap between neighbours is always one margin wide, whatever the rounding.
-}
span : { units : Float, start : Float, length : Float, unitSize : Float, margin : Float, padding : Float } -> Float
span { units, start, length, unitSize, margin, padding } =
    let
        size =
            unitsToPixels length unitSize margin

        gap =
            rounded ((unitSize + margin) * (units + length) + padding) - start - size
    in
    if isFinite length && gap /= margin then
        size + (gap - margin)

    else
        size


{-| The rect of an item that follows the pointer.
-}
draggedRect : Geometry -> Point -> Float -> Float -> Rect
draggedRect geometry at w h =
    let
        { width, height } =
            itemSize geometry w h
    in
    { left = rounded at.left, top = rounded at.top, width = width, height = height }


roundedRect : Rect -> Rect
roundedRect { left, top, width, height } =
    { left = rounded left, top = rounded top, width = rounded width, height = rounded height }


cellAt : Geometry -> Point -> Float -> Cell
cellAt geometry at w =
    let
        { margin, containerPadding, rowHeight } =
            geometry

        unitWidth =
            colWidth geometry

        left =
            case geometry.direction of
                Rtl ->
                    geometry.containerWidth - at.left - unitsToPixels w unitWidth margin.x

                Ltr ->
                    at.left
    in
    { x = rounded ((left - containerPadding.x) / (unitWidth + margin.x))
    , y = rounded ((at.top - containerPadding.y) / (rowHeight + margin.y))
    }


sizeOf : Geometry -> Rect -> GridSize
sizeOf geometry { width, height } =
    { w = max 1 (rounded ((width + geometry.margin.x) / (colWidth geometry + geometry.margin.x)))
    , h = max 1 (rounded ((height + geometry.margin.y) / (geometry.rowHeight + geometry.margin.y)))
    }


resizeInDirection : Handle -> Rect -> Extent -> Float -> Rect
resizeInDirection handle current size containerWidth =
    if isEast handle then
        { current
            | left = max 0 current.left
            , width =
                if current.left + size.width > containerWidth then
                    current.width

                else
                    size.width
            , height = size.height
        }
            |> resizeVertically handle current

    else if isWest handle then
        let
            right =
                current.left + current.width

            left =
                right - size.width
        in
        { left = max 0 left
        , top = max 0 current.top
        , width =
            if left < 0 then
                right

            else
                size.width
        , height = size.height
        }
            |> resizeVertically handle current

    else
        { current | width = size.width, height = size.height } |> resizeVertically handle current


resizeVertically : Handle -> Rect -> Rect -> Rect
resizeVertically handle current rect =
    let
        top =
            if isNorth handle then
                current.top - (rect.height - current.height)

            else
                rect.top
    in
    if isNorth handle || isSouth handle then
        { rect
            | top = max 0 top
            , height =
                if top < 0 then
                    current.height

                else
                    rect.height
        }

    else
        rect


type Strategy
    = Transform
    | Absolute
    | Scaled Float


scaleOf : Strategy -> Float
scaleOf strategy =
    case strategy of
        Scaled scale ->
            scale

        _ ->
            1


{-| The unscaled position of a node when a drag starts.
-}
dragStart : Strategy -> Point -> Point -> Point
dragStart strategy client node =
    case strategy of
        Scaled scale ->
            { left = (client.left - (client.left - node.left)) / scale, top = (client.top - (client.top - node.top)) / scale }

        _ ->
            node


style : Strategy -> Rect -> List ( String, String )
style strategy rect =
    let
        size =
            [ ( "width", px rect.width ), ( "height", px rect.height ), ( "position", "absolute" ) ]

        translate =
            "translate(" ++ px rect.left ++ "," ++ px rect.top ++ ")"
    in
    if strategy == Absolute then
        ( "top", px rect.top ) :: ( "left", px rect.left ) :: size

    else
        List.map (\name -> ( name, translate )) [ "transform", "WebkitTransform", "MozTransform", "msTransform", "OTransform" ] ++ size


px : Float -> String
px value =
    String.fromFloat value ++ "px"
