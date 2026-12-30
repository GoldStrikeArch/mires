module Resize exposing (one, rescaledPoints)

{-| The single-element half of element/resizeElements.ts.
-}

import Bounds exposing (Bounds)
import Element exposing (Element, Kind(..), Roundness(..))
import ElementBounds
import Gesture exposing (Handle(..), Modifiers)
import Number
import Point exposing (Point)
import Rough
import Scene exposing (Scene)


type Anchor
    = TopLeft
    | TopRight
    | BottomLeft
    | BottomRight
    | Center
    | EastSide
    | WestSide
    | NorthSide
    | SouthSide


rescale : Bool -> Float -> (Point -> Float) -> (Float -> Point -> Point) -> List Point -> List Point
rescale normalize size get set points =
    let
        coordinates =
            List.map get points

        least =
            List.foldl min Number.infinity coordinates

        extent =
            List.foldl max -Number.infinity coordinates - least

        scale =
            if extent == 0 then
                1

            else
                size / extent

        scaled =
            List.map (\point -> set (get point * scale) point) points

        translation =
            least - List.foldl (get >> min) Number.infinity scaled
    in
    -- Lines of two points stay where they are.
    if not normalize || List.length scaled == 2 then
        scaled

    else
        List.map (\point -> set (get point + translation) point) scaled


rescaledPoints : Bool -> Float -> Float -> Element -> List Point
rescaledPoints normalize width height { points } =
    points
        |> rescale normalize height .y (\y point -> { point | y = y })
        |> rescale normalize width .x (\x point -> { point | x = x })


{-| The bounds that an element would have with another size, without its rotation.
-}
resizedCoords : Float -> Float -> Element -> Bounds
resizedCoords width height element =
    let
        { x, y } =
            element

        points =
            rescaledPoints True width height element
    in
    if not (Element.hasPoints element) then
        { minX = x, minY = y, maxX = x + width, maxY = y + height }

    else if element.kind == Freedraw then
        Bounds.translate (Element.position element) (Bounds.of_ points)

    else
        let
            options =
                ElementBounds.roughOptions element

            drawing =
                if element.roundness == Sharp then
                    Rough.linearPath options points

                else
                    Rough.curve options points
        in
        ElementBounds.curveBounds identity (Rough.outline drawing)
            |> Bounds.translate (Element.position element)


anchorOf : Handle -> Modifiers -> Anchor
anchorOf handle { fromCenter, keepRatio } =
    let
        withRatio side corner =
            if keepRatio then
                side

            else
                corner
    in
    if fromCenter then
        Center

    else
        case handle of
            N ->
                withRatio SouthSide BottomRight

            E ->
                withRatio WestSide TopLeft

            S ->
                withRatio NorthSide TopLeft

            W ->
                withRatio EastSide BottomRight

            NE ->
                BottomLeft

            NW ->
                BottomRight

            SE ->
                TopLeft

            SW ->
                TopRight


{-| Where the corner of a rotated element goes, so that the anchor stays in place.
-}
resizedOrigin : Anchor -> Point -> Element -> Float -> Float -> Point
resizedOrigin anchor { x, y } original newW newH =
    let
        oldW =
            original.width

        oldH =
            original.height

        s =
            sin original.angle

        c =
            cos original.angle
    in
    case anchor of
        TopLeft ->
            { x = x + (oldW - newW) / 2 + (newW - oldW) / 2 * c + (oldH - newH) / 2 * s
            , y = y + (oldH - newH) / 2 + (newW - oldW) / 2 * s + (newH - oldH) / 2 * c
            }

        TopRight ->
            { x = x + (oldW - newW) / 2 * (c + 1) + (oldH - newH) / 2 * s
            , y = y + (oldH - newH) / 2 + (oldW - newW) / 2 * s + (newH - oldH) / 2 * c
            }

        BottomLeft ->
            { x = x + (oldW - newW) / 2 * (1 - c) + (newH - oldH) / 2 * s
            , y = y + (oldH - newH) / 2 * (c + 1) + (newW - oldW) / 2 * s
            }

        BottomRight ->
            { x = x + (oldW - newW) / 2 * (c + 1) + (newH - oldH) / 2 * s
            , y = y + (oldH - newH) / 2 * (c + 1) + (oldW - newW) / 2 * s
            }

        Center ->
            { x = x - (newW - oldW) / 2
            , y = y - (newH - oldH) / 2
            }

        EastSide ->
            { x = x + (oldW - newW) / 2 * (c + 1)
            , y = y + (oldW - newW) / 2 * s + (oldH - newH) / 2
            }

        WestSide ->
            { x = x + (oldW - newW) / 2 * (1 - c)
            , y = y + (newW - oldW) / 2 * s + (oldH - newH) / 2
            }

        NorthSide ->
            { x = x + (oldW - newW) / 2 + (oldH - newH) / 2 * s
            , y = y + (newH - oldH) / 2 * (c - 1)
            }

        SouthSide ->
            { x = x + (oldW - newW) / 2 + (newH - oldH) / 2 * s
            , y = y + (oldH - newH) / 2 * (c + 1)
            }


{-| The width and the height that put the dragged edge under the pointer.
-}
sizeAtPointer : Handle -> Modifiers -> Point -> Element -> Element -> ( Float, Float )
sizeAtPointer handle { fromCenter, keepRatio } pointer original latest =
    let
        start =
            resizedCoords original.width original.height original

        { x, y } =
            Point.rotate (Bounds.middle start) -original.angle pointer

        current =
            resizedCoords latest.width latest.height latest

        nextWidth =
            if Gesture.movesWest handle then
                start.maxX - x

            else if Gesture.movesEast handle then
                x - start.minX

            else
                Bounds.width start

        nextHeight =
            if Gesture.movesNorth handle then
                start.maxY - y

            else if Gesture.movesSouth handle then
                y - start.minY

            else
                Bounds.height start

        grow old value =
            if fromCenter then
                2 * value - old

            else
                value

        width =
            grow original.width (latest.width * (nextWidth / Bounds.width current))

        height =
            grow original.height (latest.height * (nextHeight / Bounds.height current))

        widthRatio =
            abs width / original.width

        heightRatio =
            abs height / original.height

        ratio =
            max widthRatio heightRatio
    in
    if not keepRatio then
        ( width, height )

    else if Gesture.isCorner handle then
        ( original.width * ratio * Number.sign width, original.height * ratio * Number.sign height )

    else
        ( width * heightRatio, height * widthRatio )


one : Handle -> Modifiers -> Element -> Point -> Scene -> Scene
one handle modifiers original pointer scene =
    case Scene.get original.id scene of
        Just latest ->
            let
                ( width, height ) =
                    sizeAtPointer handle modifiers pointer original latest

                position =
                    Element.position original

                corner =
                    if Element.isLinear original then
                        Bounds.topLeft (ElementBounds.of_ original)

                    else
                        position

                resized =
                    resizedOrigin (anchorOf handle modifiers) corner original width height

                rescaled =
                    if Element.hasPoints original then
                        rescaledPoints True width height original

                    else
                        []

                -- Lines keep their first point at the position.
                ( origin, points ) =
                    case ( Element.isLinear original, rescaled ) of
                        ( True, first :: _ ) ->
                            ( Point.add (Point.add resized (Point.subtract position corner)) first
                            , List.map (\point -> Point.subtract point first) rescaled
                            )

                        _ ->
                            ( resized, rescaled )

                shift size start =
                    if size < 0 then
                        start + size

                    else
                        start

                x =
                    shift width origin.x

                y =
                    shift height origin.y

                none =
                    Element.none
            in
            if width /= 0 && height /= 0 && isFinite x && isFinite y then
                Scene.mutate original.id
                    { none
                        | x = Just x
                        , y = Just y
                        , width = Just (abs width)
                        , height = Just (abs height)
                        , points =
                            if Element.hasPoints original then
                                Just points

                            else
                                Nothing
                    }
                    scene

            else
                scene

        Nothing ->
            scene


isFinite : Float -> Bool
isFinite x =
    not (isInfinite x || isNaN x)
