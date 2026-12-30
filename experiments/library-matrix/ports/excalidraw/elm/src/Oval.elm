module Oval exposing (Oval, distance, intersections)

import Number exposing (hypot)
import Point exposing (Point)
import Segment exposing (Segment)


{-| An ellipse.
-}
type alias Oval =
    { center : Point, halfWidth : Float, halfHeight : Float }


distance : Point -> Oval -> Float
distance point { center, halfWidth, halfHeight } =
    let
        a =
            halfWidth

        b =
            halfHeight

        translated =
            Point.add point (Point.scale -1 center)

        px =
            abs translated.x

        py =
            abs translated.y

        improve steps tx ty =
            if steps == 0 then
                { x = tx, y = ty }

            else
                let
                    ex =
                        (a * a - b * b) * tx ^ 3 / a

                    ey =
                        (b * b - a * a) * ty ^ 3 / b

                    r =
                        hypot (b * ty - ey) (a * tx - ex)

                    qx =
                        px - ex

                    qy =
                        py - ey

                    q =
                        hypot qy qx

                    x =
                        min 1 (max 0 ((qx * r / q + ex) / a))

                    y =
                        min 1 (max 0 ((qy * r / q + ey) / b))

                    t =
                        hypot y x
                in
                improve (steps - 1) (x / t) (y / t)

        nearest =
            improve 3 0.707 0.707
    in
    Point.distance translated
        { x = a * nearest.x * Number.sign translated.x, y = b * nearest.y * Number.sign translated.y }


intersections : Segment -> Oval -> List Point
intersections segment { center, halfWidth, halfHeight } =
    let
        direction =
            Point.subtract segment.end segment.start

        offset =
            Point.subtract segment.start center

        scaled { x, y } =
            { x = x / (halfWidth * halfWidth), y = y / (halfHeight * halfHeight) }

        a =
            Point.dot direction (scaled direction)

        b =
            Point.dot direction (scaled offset)

        c =
            Point.dot offset (scaled offset) - 1

        d =
            b * b - a * c

        hits =
            if d > 0 then
                [ (-b - sqrt d) / a, (-b + sqrt d) / a ]

            else if d == 0 then
                [ -b / a ]

            else
                []
    in
    hits
        |> List.filter (\t -> t >= 0 && t <= 1)
        |> List.map (\t -> Point.add segment.start (Point.scale t direction))
