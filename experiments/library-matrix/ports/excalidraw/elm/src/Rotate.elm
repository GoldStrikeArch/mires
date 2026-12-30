module Rotate exposing (rotate)

{-| The rotation in element/resizeElements.ts.
-}

import Bounds
import Element exposing (Element)
import ElementBounds
import Gesture exposing (Modifiers)
import Number
import Point exposing (Point)
import Scene exposing (Scene)


angleTo : Point -> Point -> Modifiers -> Float
angleTo pointer center { discreteAngle } =
    let
        angle =
            5 * pi / 2 + atan2 (pointer.y - center.y) (pointer.x - center.x)

        step =
            pi / 12

        shifted =
            angle + step / 2
    in
    if discreteAngle then
        shifted - Number.remainder step shifted

    else
        angle


rotate : Modifiers -> List Element -> Point -> Point -> Scene -> Scene
rotate modifiers originals center pointer scene =
    case originals of
        [ { id } ] ->
            case Scene.get id scene of
                Just element ->
                    let
                        angle =
                            angleTo pointer (Bounds.middle (ElementBounds.coords element)) modifiers

                        none =
                            Element.none
                    in
                    Scene.mutate id { none | angle = Just (Point.normalizeAngle angle) } scene

                Nothing ->
                    scene

        _ ->
            List.foldl (rotateAround center (angleTo pointer center modifiers)) scene originals
                |> Scene.triggerUpdate


rotateAround : Point -> Float -> Element -> Scene -> Scene
rotateAround center centerAngle original scene =
    case Scene.get original.id scene of
        Just element ->
            let
                from =
                    Bounds.middle (ElementBounds.coords element)

                to =
                    Point.rotate center (centerAngle + original.angle - element.angle) from

                none =
                    Element.none
            in
            Scene.mutate element.id
                { none
                    | x = Just (element.x + (to.x - from.x))
                    , y = Just (element.y + (to.y - from.y))
                    , angle = Just (Point.normalizeAngle (centerAngle + original.angle))
                }
                scene

        Nothing ->
            scene
