module HitTest exposing (isHit)

{-| element/collision.ts and element/distance.ts: is a point on or in an element?
-}

import Bounds
import Curve
import Element exposing (Element, Kind(..))
import ElementBounds
import Number
import Oval exposing (Oval)
import Point exposing (Point)
import Rough
import Segment exposing (Segment)
import Shape exposing (Shape)


isHit : Float -> Point -> Element -> Bool
isHit threshold point element =
    let
        -- The box rules out almost every element before the exact test.
        box =
            ElementBounds.unrotated element

        margin =
            { minX = box.minX - threshold
            , minY = box.minY - threshold
            , maxX = box.maxX + threshold
            , maxY = box.maxY + threshold
            }
    in
    Bounds.contains (Point.rotate (Bounds.center box) -element.angle point) margin
        && ((testsInside element && isInside point element) || distance point element <= threshold)


{-| Is the element filled, so that a hit inside counts?
-}
testsInside : Element -> Bool
testsInside element =
    (element.kind /= Arrow)
        && not (Element.isTransparent element)
        && (not (Element.hasPoints element) || Rough.isLoop element.points)


{-| Counts how often a ray from the point crosses the outline: an odd number means inside.
-}
isInside : Point -> Element -> Bool
isInside point element =
    let
        bounds =
            ElementBounds.of_ element
    in
    if (Element.hasPoints element && not (Rough.isLoop element.points)) || not (Bounds.contains point bounds) then
        False

    else
        let
            center =
                Bounds.middle bounds

            fromCenter =
                Point.subtract point center

            direction =
                if Point.magnitudeSquared fromCenter < 0.1 * 0.1 then
                    { x = 0, y = 1 }

                else
                    fromCenter

            away =
                Point.normalize direction
                    |> Point.scale (max element.width element.height * 2)
                    |> Point.add center

            hits =
                intersections { start = point, end = away } element
        in
        modBy 2 (countDistinct hits []) == 1


countDistinct : List Point -> List Point -> Int
countDistinct hits earlier =
    case hits of
        [] ->
            0

        hit :: others ->
            if List.any (Point.isNear hit) earlier then
                countDistinct others (hit :: earlier)

            else
                1 + countDistinct others (hit :: earlier)


ovalOf : Element -> Oval
ovalOf element =
    { center = Bounds.center (ElementBounds.of_ element)
    , halfWidth = element.width / 2
    , halfHeight = element.height / 2
    }


{-| From the point to the outline. A box stays unrotated and the point turns the other way.
-}
distance : Point -> Element -> Float
distance point element =
    if Element.hasPoints element then
        shapeDistance point (Shape.of_ element)

    else
        let
            unrotated =
                Point.rotate (Bounds.center (ElementBounds.of_ element)) -element.angle point
        in
        if element.kind == Ellipse then
            Oval.distance unrotated (ovalOf element)

        else
            shapeDistance unrotated (Shape.of_ element)


shapeDistance : Point -> Shape -> Float
shapeDistance point { lines, curves } =
    (List.map (Segment.distance point) lines ++ List.map (Curve.distance point) curves)
        |> List.foldl min Number.infinity


intersections : Segment -> Element -> List Point
intersections segment element =
    let
        bounds =
            ElementBounds.of_ element
    in
    if not (Bounds.intersects (Segment.bounds segment) bounds) then
        []

    else if Element.hasPoints element then
        shapeIntersections segment (Shape.of_ element)

    else
        let
            center =
                Bounds.center bounds

            unrotated =
                { start = Point.rotate center -element.angle segment.start
                , end = Point.rotate center -element.angle segment.end
                }

            hits =
                if element.kind == Ellipse then
                    Oval.intersections unrotated (ovalOf element)

                else
                    shapeIntersections unrotated (Shape.of_ element)
        in
        List.map (Point.rotate center element.angle) hits


shapeIntersections : Segment -> Shape -> List Point
shapeIntersections segment { lines, curves } =
    let
        bounds =
            Segment.bounds segment
    in
    List.filterMap (\line -> Segment.intersection line segment) lines
        ++ (curves
                -- The bounds are the cheap check.
                |> List.filter (\curve -> Bounds.intersects (Curve.bounds curve) bounds)
                |> List.filterMap (Curve.intersection segment)
           )
