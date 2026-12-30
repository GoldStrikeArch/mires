module Drag exposing (drag)

{-| element/dragElements.ts, without snapping.
-}

import Element exposing (Element)
import ElementBounds
import Point exposing (Point)
import Scene exposing (Scene)


{-| Moves the elements by an offset from where the gesture found them.
-}
drag : List Element -> Point -> Maybe Float -> Scene -> Scene
drag originals offset gridSize scene =
    let
        toGrid value =
            case gridSize of
                Just size ->
                    toFloat (round (value / size)) * size

                Nothing ->
                    value

        bounds =
            ElementBounds.common originals

        dx =
            toGrid (bounds.minX + offset.x) - bounds.minX

        dy =
            toGrid (bounds.minY + offset.y) - bounds.minY

        none =
            Element.none

        move original =
            Scene.mutate original.id { none | x = Just (original.x + dx), y = Just (original.y + dy) }
    in
    List.foldl move scene originals
