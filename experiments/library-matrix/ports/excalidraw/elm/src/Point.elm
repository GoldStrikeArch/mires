module Point exposing (Point, add, between, distance, dot, isNear, magnitudeSquared, normalize, normalizeAngle, origin, precision, rotate, scale, subtract)

import Number


{-| A point, or a vector between two points.
-}
type alias Point =
    { x : Float, y : Float }


precision : Float
precision =
    1.0e-4


origin : Point
origin =
    { x = 0, y = 0 }


add : Point -> Point -> Point
add a b =
    { x = a.x + b.x, y = a.y + b.y }


{-| `subtract a b` is a - b.
-}
subtract : Point -> Point -> Point
subtract a b =
    { x = a.x - b.x, y = a.y - b.y }


scale : Float -> Point -> Point
scale factor { x, y } =
    { x = x * factor, y = y * factor }


dot : Point -> Point -> Float
dot a b =
    a.x * b.x + a.y * b.y


magnitudeSquared : Point -> Float
magnitudeSquared point =
    dot point point


between : Point -> Point -> Point
between a b =
    { x = (a.x + b.x) / 2, y = (a.y + b.y) / 2 }


distance : Point -> Point -> Float
distance a b =
    Number.hypot (b.x - a.x) (b.y - a.y)


isNear : Point -> Point -> Bool
isNear a b =
    abs (a.x - b.x) < precision && abs (a.y - b.y) < precision


normalize : Point -> Point
normalize point =
    let
        magnitude =
            sqrt (magnitudeSquared point)
    in
    if magnitude == 0 then
        origin

    else
        { x = point.x / magnitude, y = point.y / magnitude }


rotate : Point -> Float -> Point -> Point
rotate center angle point =
    let
        dx =
            point.x - center.x

        dy =
            point.y - center.y
    in
    { x = dx * cos angle - dy * sin angle + center.x
    , y = dx * sin angle + dy * cos angle + center.y
    }


normalizeAngle : Float -> Float
normalizeAngle angle =
    let
        fullTurn =
            2 * pi
    in
    if angle < 0 then
        Number.remainder fullTurn angle + fullTurn

    else
        Number.remainder fullTurn angle
