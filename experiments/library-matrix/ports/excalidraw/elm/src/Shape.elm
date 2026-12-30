module Shape exposing (Shape, of_)

{-| An element as line segments and curves, for hit tests: element/utils.ts and the collision part of
element/shape.ts.
-}

import Array exposing (Array)
import Bounds
import Curve exposing (Curve)
import Element exposing (Element, Kind(..), Roundness(..))
import Point exposing (Point)
import Rough exposing (Op(..))
import Segment exposing (Segment)


{-| Boxes are in their unrotated position, and elements with points in their rotated one.
-}
type alias Shape =
    { lines : List Segment, curves : List Curve }


of_ : Element -> Shape
of_ element =
    case element.kind of
        Line ->
            path element

        Arrow ->
            path element

        Freedraw ->
            path element

        Diamond ->
            diamond element

        Rectangle ->
            rectangle element

        Marquee ->
            rectangle element

        Ellipse ->
            { lines = [], curves = [] }


distanceSquared : Point -> Point -> Float
distanceSquared a b =
    (a.x - b.x) ^ 2 + (a.y - b.y) ^ 2


distanceToSegmentSquared : Point -> Point -> Point -> Float
distanceToSegmentSquared p v w =
    let
        length =
            distanceSquared v w
    in
    if length == 0 then
        distanceSquared p v

    else
        let
            t =
                ((p.x - v.x) * (w.x - v.x) + (p.y - v.y) * (w.y - v.y)) / length
        in
        distanceSquared p (Point.add v (Point.scale (max 0 (min 1 t)) (Point.subtract w v)))


{-| Ramer–Douglas–Peucker, from points-on-curve.
-}
simplify : Float -> List Point -> List Point
simplify epsilon points =
    let
        all =
            Array.fromList points
    in
    List.take 1 points ++ simplifyRange epsilon all 0 (Array.length all - 1)


{-| The points to keep after the first one.
-}
simplifyRange : Float -> Array Point -> Int -> Int -> List Point
simplifyRange epsilon points start end =
    case ( Array.get start points, Array.get end points ) of
        ( Just first, Just last ) ->
            let
                farther i ( most, farthest ) =
                    case Array.get i points of
                        Just point ->
                            let
                                distance =
                                    distanceToSegmentSquared point first last
                            in
                            if distance > most then
                                ( distance, i )

                            else
                                ( most, farthest )

                        Nothing ->
                            ( most, farthest )

                ( greatest, position ) =
                    List.foldl farther ( 0, 1 ) (List.range (start + 1) (end - 1))
            in
            if sqrt greatest > epsilon then
                simplifyRange epsilon points start position ++ simplifyRange epsilon points position end

            else
                [ last ]

        _ ->
            []


cornerRadius : Element -> Float -> Float
cornerRadius { roundness } size =
    case roundness of
        Sharp ->
            0

        Proportional ->
            size * 0.25

        Adaptive ->
            if size <= 32 / 0.25 then
                size * 0.25

            else
                32


{-| The path of an element with points, rotated but still relative to its position.
-}
collisionOps : Element -> List Op
collisionOps element =
    let
        position =
            Element.position element

        center =
            Bounds.center (Bounds.of_ (List.map (Point.add position) element.points))

        rotated point =
            Point.subtract (Point.rotate center element.angle (Point.add position point)) position

        curve through =
            Rough.curve
                { seed = element.seed, roughness = 0, multiStroke = False, preserveVertices = True, fill = False }
                through
                |> Rough.outline
                |> List.take (List.length element.points)

        ops =
            if element.kind == Freedraw then
                curve (simplify 0.75 element.points)

            else if element.roundness /= Sharp then
                curve element.points

            else
                List.map MoveTo (List.take 1 element.points) ++ List.map LineTo (List.drop 1 element.points)
    in
    List.map (Rough.mapOp rotated) ops


path : Element -> Shape
path element =
    let
        placed =
            Point.add (Element.position element)

        draw op ( previous, shape ) =
            case op of
                MoveTo point ->
                    ( point, shape )

                LineTo point ->
                    ( point, { shape | lines = { start = placed previous, end = placed point } :: shape.lines } )

                CurveTo control1 control2 end ->
                    ( end
                    , { shape
                        | curves =
                            { start = placed previous
                            , control1 = placed control1
                            , control2 = placed control2
                            , end = placed end
                            }
                                :: shape.curves
                      }
                    )

        ( _, { lines, curves } ) =
            List.foldl draw ( Point.origin, { lines = [], curves = [] } ) (collisionOps element)
    in
    { lines = List.reverse lines, curves = List.reverse curves }


{-| The sides that join four corner curves, which are in order around the shape.
-}
withSides : Curve -> Curve -> Curve -> Curve -> Shape
withSides a b c d =
    { lines =
        [ { start = a.end, end = b.start }
        , { start = b.end, end = c.start }
        , { start = c.end, end = d.start }
        , { start = d.end, end = a.start }
        ]
    , curves = [ a, b, c, d ]
    }


rectangle : Element -> Shape
rectangle element =
    let
        rounded =
            cornerRadius element (min element.width element.height)

        radius =
            if rounded == 0 then
                0.01

            else
                rounded

        left =
            element.x

        top =
            element.y

        right =
            left + element.width

        bottom =
            top + element.height

        -- From one end of a corner two thirds of the way to its vertex.
        corner start vertex end =
            let
                towards point =
                    { x = point.x + 2 / 3 * (vertex.x - point.x), y = point.y + 2 / 3 * (vertex.y - point.y) }
            in
            { start = start, control1 = towards start, control2 = towards end, end = end }
    in
    withSides
        (corner (Point left (top + radius)) (Point left top) (Point (left + radius) top))
        (corner (Point (right - radius) top) (Point right top) (Point right (top + radius)))
        (corner (Point right (bottom - radius)) (Point right bottom) (Point (right - radius) bottom))
        (corner (Point (left + radius) bottom) (Point left bottom) (Point left (bottom - radius)))


diamond : Element -> Shape
diamond element =
    let
        { x, y, width, height } =
            element

        -- One more, because roughjs could not draw a 0.
        topX =
            toFloat (floor (width / 2)) + 1

        rightY =
            toFloat (floor (height / 2)) + 1

        radius side =
            if element.roundness == Sharp then
                side * 0.01

            else
                cornerRadius element (abs side)

        vertical =
            radius topX

        horizontal =
            radius rightY

        corner vertex from to =
            { start = Point.add vertex from, control1 = vertex, control2 = vertex, end = Point.add vertex to }
    in
    withSides
        (corner (Point (x + width) (y + rightY)) (Point -vertical -horizontal) (Point -vertical horizontal))
        (corner (Point (x + topX) (y + height)) (Point vertical -horizontal) (Point -vertical -horizontal))
        (corner (Point x (y + rightY)) (Point vertical horizontal) (Point vertical -horizontal))
        (corner (Point (x + topX) y) (Point -vertical horizontal) (Point vertical horizontal))
