module Segment exposing (Segment, bounds, distance, intersection)

import Bounds exposing (Bounds)
import Point exposing (Point)


type alias Segment =
    { start : Point, end : Point }


bounds : Segment -> Bounds
bounds { start, end } =
    { minX = min start.x end.x, minY = min start.y end.y, maxX = max start.x end.x, maxY = max start.y end.y }


distance : Point -> Segment -> Float
distance point { start, end } =
    let
        direction =
            Point.subtract end start

        lengthSquared =
            Point.magnitudeSquared direction

        along =
            if lengthSquared == 0 then
                -1

            else
                Point.dot (Point.subtract point start) direction / lengthSquared

        nearest =
            if along < 0 then
                start

            else if along > 1 then
                end

            else
                Point.add start (Point.scale along direction)
    in
    sqrt (Point.magnitudeSquared (Point.subtract point nearest))


intersection : Segment -> Segment -> Maybe Point
intersection a b =
    case lineIntersection a b of
        Just point ->
            if passes point b && passes point a then
                Just point

            else
                Nothing

        Nothing ->
            Nothing


passes : Point -> Segment -> Bool
passes point segment =
    distance point segment < Point.precision


{-| Where the infinite lines through two segments meet.
-}
lineIntersection : Segment -> Segment -> Maybe Point
lineIntersection a b =
    let
        a1 =
            a.end.y - a.start.y

        b1 =
            a.start.x - a.end.x

        a2 =
            b.end.y - b.start.y

        b2 =
            b.start.x - b.end.x

        d =
            a1 * b2 - a2 * b1
    in
    if d == 0 then
        Nothing

    else
        let
            c1 =
                a1 * a.start.x + b1 * a.start.y

            c2 =
                a2 * b.start.x + b2 * b.start.y
        in
        Just { x = (c1 * b2 - c2 * b1) / d, y = (a1 * c2 - a2 * c1) / d }
