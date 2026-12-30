module Constraints exposing (Context, applyPosition, applySize, boundLayout, defaults, snapToGrid)

{-| core/constraints and core/validation.
-}

import Array
import Model exposing (..)
import Numbers exposing (clamped, infinity, isFinite)
import Positions exposing (columnWidth)


type alias Context =
    { geometry : Geometry, containerHeight : Float }


defaults : List Constraint
defaults =
    [ GridBounds, MinMaxSize ]


snapToGrid : Float -> Float -> Result String Constraint
snapToGrid stepX stepY =
    if stepX <= 0 || stepY <= 0 then
        Err
            ("snapToGrid: step values must be positive (got stepX="
                ++ String.fromFloat stepX
                ++ ", stepY="
                ++ String.fromFloat stepY
                ++ ")"
            )

    else
        Ok (SnapToGrid stepX stepY)


{-| Applies the constraints of the grid, then those of the item.
-}
applyPosition : List Constraint -> Item -> Context -> Cell -> Cell
applyPosition constraints item context cell =
    let
        apply constraint current =
            constrainPosition constraint item context current
    in
    List.foldl apply (List.foldl apply cell constraints) item.constraints


applySize : List Constraint -> Item -> Handle -> Context -> GridSize -> GridSize
applySize constraints item handle context size =
    let
        apply constraint current =
            constrainSize constraint item handle context current
    in
    List.foldl apply (List.foldl apply size constraints) item.constraints


constrainPosition : Constraint -> Item -> Context -> Cell -> Cell
constrainPosition constraint item context cell =
    case constraint of
        GridBounds ->
            withinRows context.geometry.maxRows item context cell

        ContainerBounds ->
            withinRows (containerRows context) item context cell

        SnapToGrid stepX stepY ->
            { x = toFloat (round (cell.x / stepX)) * stepX, y = toFloat (round (cell.y / stepY)) * stepY }

        MinMaxSize ->
            cell

        AspectRatio _ ->
            cell


withinRows : Float -> Item -> Context -> Cell -> Cell
withinRows rows item { geometry } cell =
    { x = clamped cell.x 0 (max 0 (geometry.cols - item.w)), y = clamped cell.y 0 (max 0 (rows - item.h)) }


containerRows : Context -> Float
containerRows { geometry, containerHeight } =
    if containerHeight > 0 then
        toFloat (floor ((containerHeight + geometry.margin.y) / (geometry.rowHeight + geometry.margin.y)))

    else
        geometry.maxRows


constrainSize : Constraint -> Item -> Handle -> Context -> GridSize -> GridSize
constrainSize constraint item handle context size =
    case constraint of
        GridBounds ->
            sizeWithinRows context.geometry.maxRows item handle context size

        ContainerBounds ->
            sizeWithinRows (containerRows context) item handle context size

        MinMaxSize ->
            { w = clamped size.w (Maybe.withDefault 1 item.limits.minW) (Maybe.withDefault infinity item.limits.maxW)
            , h = clamped size.h (Maybe.withDefault 1 item.limits.minH) (Maybe.withDefault infinity item.limits.maxH)
            }

        AspectRatio ratio ->
            let
                { cols, containerWidth, margin, rowHeight } =
                    context.geometry

                pixelHeight =
                    (columnWidth cols containerWidth margin.x 0 * size.w + margin.x * max 0 (size.w - 1)) / ratio
            in
            { size | h = max 1 (toFloat (round ((pixelHeight + margin.y) / (rowHeight + margin.y)))) }

        SnapToGrid _ _ ->
            size


sizeWithinRows : Float -> Item -> Handle -> Context -> GridSize -> GridSize
sizeWithinRows rows item handle { geometry } size =
    let
        maxW =
            if isWest handle then
                item.x + item.w

            else
                geometry.cols - item.x

        maxH =
            if isNorth handle then
                item.y + item.h

            else
                rows - item.y
    in
    { w = clamped size.w 1 (max 1 maxW), h = clamped size.h 1 (max 1 maxH) }


maxGridRows : Float
maxGridRows =
    10000


{-| The layout within the bounds of the grid, or nothing when it is already.
-}
boundLayout : Float -> Float -> Layout -> Maybe Layout
boundLayout cols maxRows layout =
    let
        widthLimit =
            if isFinite cols then
                max 1 cols

            else
                1

        rowLimit =
            if isFinite maxRows then
                max 1 (min maxGridRows maxRows)

            else
                maxGridRows

        ( output, hasChanged ) =
            Array.foldl
                (\item ( items, changed ) ->
                    case boundItem widthLimit rowLimit item of
                        Just inside ->
                            ( Array.push inside items, True )

                        Nothing ->
                            ( Array.push item items, changed )
                )
                ( Array.empty, False )
                layout
    in
    if hasChanged then
        Just output

    else
        Nothing


boundItem : Float -> Float -> Item -> Maybe Item
boundItem widthLimit rowLimit item =
    let
        w =
            length widthLimit item.w

        h =
            length rowLimit item.h

        x =
            bounded 0 (widthLimit - w) item.x

        y =
            if item.y == infinity then
                item.y

            else
                bounded 0 rowLimit item.y

        limits =
            boundLimits widthLimit rowLimit item.limits
    in
    if x == item.x && y == item.y && w == item.w && h == item.h && limits == item.limits then
        Nothing

    else
        Just { item | origin = Nothing, x = x, y = y, w = w, h = h, limits = limits }


bounded : Float -> Float -> Float -> Float
bounded lower upper value =
    if value == infinity then
        upper

    else if not (isFinite value) then
        lower

    else
        max lower (min value upper)


length : Float -> Float -> Float
length upper value =
    if value == infinity then
        upper

    else if not (isFinite value) || value <= 0 then
        1

    else
        min value upper


boundLimits : Float -> Float -> Limits -> Limits
boundLimits widthLimit rowLimit { minW, maxW, minH, maxH } =
    let
        boundedMinW =
            Maybe.map (minimum widthLimit) minW

        boundedMinH =
            Maybe.map (minimum rowLimit) minH
    in
    { minW = boundedMinW
    , maxW = Maybe.map (maximum boundedMinW) maxW
    , minH = boundedMinH
    , maxH = Maybe.map (maximum boundedMinH) maxH
    }


minimum : Float -> Float -> Float
minimum upper value =
    if value == infinity then
        upper

    else if isFinite value then
        min value upper

    else
        1


maximum : Maybe Float -> Float -> Float
maximum minValue value =
    let
        lower =
            Maybe.withDefault 0 minValue

        raised =
            if isNaN value || value < lower then
                lower

            else
                value
    in
    if raised > 0 then
        raised

    else
        max 1 (Maybe.withDefault 1 minValue)
