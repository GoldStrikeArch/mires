module ResizeMany exposing (resize)

{-| The other half of element/resizeElements.ts: resizes a whole selection.
-}

import Bounds exposing (Bounds)
import Element exposing (Element, Update)
import ElementBounds
import Gesture exposing (Handle, Modifiers)
import Number
import Point exposing (Point)
import Resize
import Scene exposing (Scene)


resize : Handle -> Modifiers -> List Element -> Point -> Scene -> Scene
resize handle modifiers originals pointer scene =
    case originals of
        [ original ] ->
            Resize.one handle modifiers original pointer scene

        _ ->
            many handle modifiers originals pointer scene


many : Handle -> Modifiers -> List Element -> Point -> Scene -> Scene
many handle modifiers originals pointer scene =
    let
        bounds =
            ElementBounds.common originals

        anchor =
            fixedPoint handle modifiers bounds

        ( pointerWidth, nextHeight ) =
            sizeAtPointer handle modifiers bounds (Point.subtract pointer anchor)

        ratio =
            Bounds.width bounds / Bounds.height bounds

        nextWidth =
            if modifiers.keepRatio && abs (pointerWidth / nextHeight - ratio) > 0.001 then
                nextHeight * ratio

            else
                pointerWidth

        latest =
            List.filterMap (\{ id } -> Scene.get id scene) originals

        ( scaleX, scaleY ) =
            scales handle
                (modifiers.keepRatio || List.any (\{ angle, groupIds } -> angle /= 0 || groupIds /= []) latest)
                (abs nextWidth / Bounds.width bounds)
                (abs nextHeight / Bounds.height bounds)

        change =
            { anchor = anchor
            , scaleX = scaleX
            , scaleY = scaleY
            , flipX =
                (Gesture.movesEast handle && pointer.x < anchor.x)
                    || (Gesture.movesWest handle && pointer.x > anchor.x)
            , flipY =
                (Gesture.movesSouth handle && pointer.y < anchor.y)
                    || (Gesture.movesNorth handle && pointer.y > anchor.y)
            }

        updates =
            List.map (\original -> ( original.id, updateOf change original )) originals
    in
    if pointerWidth == 0 || nextHeight == 0 then
        scene

    else
        List.foldl (\( id, update ) -> Scene.mutate id update) scene updates
            |> Scene.triggerUpdate


updateOf : { anchor : Point, scaleX : Float, scaleY : Float, flipX : Bool, flipY : Bool } -> Element -> Update
updateOf { anchor, scaleX, scaleY, flipX, flipY } original =
    let
        none =
            Element.none

        hasPoints =
            Element.hasPoints original

        width =
            original.width * scaleX

        height =
            original.height * scaleY

        factorOf isFlipped =
            if isFlipped then
                -1

            else
                1

        factorX =
            factorOf flipX

        factorY =
            factorOf flipY

        -- A box has its position at the other corner once it is mirrored.
        shift isFlipped size =
            if isFlipped && not hasPoints then
                size

            else
                0
    in
    { none
        | x = Just (anchor.x + factorX * ((original.x - anchor.x) * scaleX + shift flipX width))
        , y = Just (anchor.y + factorY * ((original.y - anchor.y) * scaleY + shift flipY height))
        , width = Just width
        , height = Just height
        , angle = Just (Point.normalizeAngle (original.angle * factorX * factorY))
        , points =
            if hasPoints then
                Just (Resize.rescaledPoints False (width * factorX) (height * factorY) original)

            else
                Nothing
    }


{-| The point on the other side of the selection, which does not move.
-}
fixedPoint : Handle -> Modifiers -> Bounds -> Point
fixedPoint handle { fromCenter } bounds =
    if fromCenter then
        Bounds.middle bounds

    else
        let
            center =
                Bounds.center bounds
        in
        { x =
            if Gesture.movesEast handle then
                bounds.minX

            else if Gesture.movesWest handle then
                bounds.maxX

            else
                center.x
        , y =
            if Gesture.movesSouth handle then
                bounds.minY

            else if Gesture.movesNorth handle then
                bounds.maxY

            else
                center.y
        }


{-| The width and the height of the whole selection, with the pointer this far from the fixed point.
-}
sizeAtPointer : Handle -> Modifiers -> Bounds -> Point -> ( Float, Float )
sizeAtPointer handle { fromCenter, keepRatio } bounds reach =
    let
        factor =
            if fromCenter then
                2

            else
                1

        width =
            Bounds.width bounds

        height =
            Bounds.height bounds
    in
    if keepRatio then
        let
            scale =
                max (abs reach.x / width) (abs reach.y / height) * factor
        in
        ( width * scale * Number.sign reach.x, height * scale * Number.sign reach.y )

    else
        ( if Gesture.isHorizontal handle then
            abs reach.x * factor

          else
            width
        , if Gesture.isVertical handle then
            abs reach.y * factor

          else
            height
        )


{-| The factors for both sides. Rotated and grouped elements keep their ratio.
-}
scales : Handle -> Bool -> Float -> Float -> ( Float, Float )
scales handle keepsRatio ratioX ratioY =
    if keepsRatio then
        let
            scale =
                if Gesture.isCorner handle then
                    max ratioX ratioY

                else if Gesture.isHorizontal handle then
                    ratioX

                else
                    ratioY
        in
        ( scale, scale )

    else
        ( if Gesture.isHorizontal handle then
            ratioX

          else
            1
        , if Gesture.isVertical handle then
            ratioY

          else
            1
        )
