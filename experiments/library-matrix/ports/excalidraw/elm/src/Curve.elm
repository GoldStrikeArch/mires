module Curve exposing (Curve, bounds, distance, intersection)

import Bounds exposing (Bounds)
import Number
import Point exposing (Point)
import Segment exposing (Segment)


{-| A cubic Bézier curve.
-}
type alias Curve =
    { start : Point, control1 : Point, control2 : Point, end : Point }


blend : Float -> Float -> Float -> Float -> Float -> Float
blend t a b c d =
    (1 - t) ^ 3 * a + 3 * (1 - t) ^ 2 * t * b + 3 * (1 - t) * t ^ 2 * c + t ^ 3 * d


at : Curve -> Float -> Point
at { start, control1, control2, end } t =
    { x = blend t start.x control1.x control2.x end.x
    , y = blend t start.y control1.y control2.y end.y
    }


isUnit : Float -> Bool
isUnit t =
    t >= 0 && t <= 1


bounds : Curve -> Bounds
bounds { start, control1, control2, end } =
    let
        ( minX, maxX ) =
            range start.x control1.x control2.x end.x

        ( minY, maxY ) =
            range start.y control1.y control2.y end.y
    in
    { minX = minX, minY = minY, maxX = maxX, maxY = maxY }


range : Float -> Float -> Float -> Float -> ( Float, Float )
range p0 p1 p2 p3 =
    List.foldl
        (\value ( low, high ) -> ( min low value, max high value ))
        ( min p0 p3, max p0 p3 )
        (extremes p0 p1 p2 p3)


{-| The values of one coordinate at its turning points.
-}
extremes : Float -> Float -> Float -> Float -> List Float
extremes p0 p1 p2 p3 =
    let
        i =
            p1 - p0

        j =
            p2 - p1

        k =
            p3 - p2

        a =
            3 * i - 6 * j + 3 * k

        b =
            6 * j - 6 * i

        c =
            3 * i

        discriminant =
            b * b - 4 * a * c

        turningPoints =
            if discriminant < 0 then
                []

            else if a == 0 then
                [ -c / b ]

            else
                [ (-b + sqrt discriminant) / (2 * a), (-b - sqrt discriminant) / (2 * a) ]
    in
    turningPoints
        |> List.filter isUnit
        |> List.map (\t -> blend t p0 p1 p2 p3)


distance : Point -> Curve -> Float
distance point curve =
    Point.distance point (closestPoint point curve)


closestPoint : Point -> Curve -> Point
closestPoint point curve =
    let
        tolerance =
            1.0e-3

        distanceAt t =
            Point.distance point (at curve t)

        ( closest, _ ) =
            List.foldl
                (\step ( best, least ) ->
                    let
                        found =
                            distanceAt (toFloat step / 30)
                    in
                    if found < least then
                        ( step, found )

                    else
                        ( best, least )
                )
                ( 0, Number.infinity )
                (List.range 0 29)

        -- A binary search for the minimum between the neighbors of the closest step.
        search low high middle =
            if high - low <= tolerance then
                middle

            else
                let
                    next =
                        (high + low) / 2
                in
                if distanceAt (next - tolerance) < distanceAt (next + tolerance) then
                    search low next next

                else
                    search next high next

        start =
            max (toFloat (closest - 1) / 30) 0
    in
    at curve (search start (min (toFloat (closest + 1) / 30) 1) start)


{-| The first point that the search finds, if any.
-}
intersection : Segment -> Curve -> Maybe Point
intersection segment curve =
    let
        difference t s =
            Point.scale s (Point.subtract segment.end segment.start)
                |> Point.add segment.start
                |> Point.subtract (at curve t)

        search guesses =
            case guesses of
                [] ->
                    Nothing

                guess :: others ->
                    case solve difference 10 guess 0 of
                        Just ( t, s ) ->
                            if isUnit t && isUnit s then
                                Just (at curve t)

                            else
                                search others

                        Nothing ->
                            search others
    in
    search [ 0.5, 0.2, 0.8 ]


{-| Newton's method for a zero of the function near `t` and `s`.
-}
solve : (Float -> Float -> Point) -> Int -> Float -> Float -> Maybe ( Float, Float )
solve f steps t s =
    if steps == 0 then
        Nothing

    else
        let
            value =
                f t s

            ( xt, xs ) =
                gradient (\a b -> (f a b).x) t s

            ( yt, ys ) =
                gradient (\a b -> (f a b).y) t s

            determinant =
                xt * ys - xs * yt
        in
        if determinant == 0 then
            Nothing

        else
            let
                nextT =
                    t + (ys / determinant * -value.x + -xs / determinant * -value.y)

                nextS =
                    s + (-yt / determinant * -value.x + xt / determinant * -value.y)

                next =
                    f nextT nextS
            in
            if max (abs next.x) (abs next.y) < 1.0e-3 then
                Just ( nextT, nextS )

            else
                solve f (steps - 1) nextT nextS


{-| The partial derivatives, by central differences.
-}
gradient : (Float -> Float -> Float) -> Float -> Float -> ( Float, Float )
gradient f t s =
    let
        delta =
            1.0e-6
    in
    ( (f (t + delta) s - f (t - delta) s) / (2 * delta)
    , (f t (s + delta) - f t (s - delta)) / (2 * delta)
    )
