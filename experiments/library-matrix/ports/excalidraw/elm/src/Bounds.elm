module Bounds exposing (Bounds, bottomRight, center, contains, empty, extend, height, intersects, middle, of_, topLeft, translate, union, width)

import Number
import Point exposing (Point)


{-| An axis-aligned box.
-}
type alias Bounds =
    { minX : Float, minY : Float, maxX : Float, maxY : Float }


empty : Bounds
empty =
    { minX = Number.infinity, minY = Number.infinity, maxX = -Number.infinity, maxY = -Number.infinity }


of_ : List Point -> Bounds
of_ points =
    List.foldl extend empty points


extend : Point -> Bounds -> Bounds
extend { x, y } bounds =
    { minX = min bounds.minX x, minY = min bounds.minY y, maxX = max bounds.maxX x, maxY = max bounds.maxY y }


union : Bounds -> Bounds -> Bounds
union a b =
    { minX = min a.minX b.minX, minY = min a.minY b.minY, maxX = max a.maxX b.maxX, maxY = max a.maxY b.maxY }


translate : Point -> Bounds -> Bounds
translate { x, y } { minX, minY, maxX, maxY } =
    { minX = minX + x, minY = minY + y, maxX = maxX + x, maxY = maxY + y }


width : Bounds -> Float
width { minX, maxX } =
    maxX - minX


height : Bounds -> Float
height { minY, maxY } =
    maxY - minY


topLeft : Bounds -> Point
topLeft { minX, minY } =
    { x = minX, y = minY }


bottomRight : Bounds -> Point
bottomRight { maxX, maxY } =
    { x = maxX, y = maxY }


{-| The center as the package computes it from bounds.
-}
center : Bounds -> Point
center bounds =
    { x = bounds.minX + width bounds / 2, y = bounds.minY + height bounds / 2 }


{-| The center of two corners, which rounds differently.
-}
middle : Bounds -> Point
middle bounds =
    Point.between (topLeft bounds) (bottomRight bounds)


contains : Point -> Bounds -> Bool
contains { x, y } { minX, minY, maxX, maxY } =
    x <= maxX && x >= minX && y <= maxY && y >= minY


intersects : Bounds -> Bounds -> Bool
intersects a b =
    a.minX < b.maxX && a.maxX > b.minX && a.minY < b.maxY && a.maxY > b.minY
