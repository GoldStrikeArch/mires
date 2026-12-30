module Rough exposing (Op(..), Options, curve, isLoop, linearPath, mapOp, outline, polygon)

{-| The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons and curves with
their solid fill.
-}

import Point exposing (Point)
import Random exposing (Random)


type Op
    = MoveTo Point
    | LineTo Point
    | CurveTo Point Point Point


type OpSet
    = Path (List Op)
    | FillPath (List Op)


type alias Drawing =
    List OpSet


type alias Options =
    { seed : Int
    , roughness : Float
    , multiStroke : Bool
    , preserveVertices : Bool
    , fill : Bool
    }


maxRandomnessOffset : Float
maxRandomnessOffset =
    2


bowing : Float
bowing =
    1


curveTightness : Float
curveTightness =
    0


fillShapeRoughnessGain : Float
fillShapeRoughnessGain =
    0.8


mapOp : (Point -> Point) -> Op -> Op
mapOp change op =
    case op of
        MoveTo point ->
            MoveTo (change point)

        LineTo point ->
            LineTo (change point)

        CurveTo control1 control2 end ->
            CurveTo (change control1) (change control2) (change end)


{-| Are the first and the last point close enough to close the path?
-}
isLoop : List Point -> Bool
isLoop points =
    case ( points, List.reverse points ) of
        ( first :: _ :: _ :: _, last :: _ ) ->
            Point.distance first last <= 8

        _ ->
            False


{-| The outline of a drawing.
-}
outline : Drawing -> List Op
outline drawing =
    case drawing of
        (Path ops) :: _ ->
            ops

        (FillPath _) :: others ->
            outline others

        [] ->
            []


linearPath : Options -> List Point -> Drawing
linearPath options points =
    [ Path (Tuple.first (linearOps options points options.seed)) ]


polygon : Options -> List Point -> Drawing
polygon options points =
    let
        ( path, seed ) =
            linearOps options (points ++ List.take 1 points) options.seed
    in
    if options.fill then
        [ FillPath (Tuple.first (solidFill options points seed)), Path path ]

    else
        [ Path path ]


curve : Options -> List Point -> Drawing
curve options points =
    let
        ( path, seed ) =
            curveOps options points options.seed
    in
    if options.fill && List.length points >= 3 then
        let
            smooth =
                { options
                    | multiStroke = False
                    , roughness =
                        if options.roughness == 0 then
                            0

                        else
                            options.roughness + fillShapeRoughnessGain
                }
        in
        [ FillPath (mergeShape (Tuple.first (curveOps smooth points seed))), Path path ]

    else
        [ Path path ]


offset : Options -> Float -> Float -> Random Float
offset { roughness } gain x =
    Random.map (\value -> roughness * gain * (value * (x - -x) + -x)) Random.roughjs


jitter : Options -> Float -> Point -> Random Point
jitter options reach point =
    Random.map2 (\x y -> { x = point.x + x, y = point.y + y })
        (offset options 1 reach)
        (offset options 1 reach)


line : Options -> Bool -> Point -> Point -> Random (List Op)
line options isOverlay a b =
    let
        lengthSquared =
            (a.x - b.x) ^ 2 + (a.y - b.y) ^ 2

        length =
            sqrt lengthSquared

        gain =
            if length < 200 then
                1

            else if length > 500 then
                0.4

            else
                -0.0016668 * length + 1.233334

        full =
            if maxRandomnessOffset * maxRandomnessOffset * 100 > lengthSquared then
                length / 10

            else
                maxRandomnessOffset

        reach =
            if isOverlay then
                full / 2

            else
                full

        shift =
            Random.map2 Point (offset options gain reach) (offset options gain reach)

        vertexShift =
            if options.preserveVertices then
                Random.succeed Point.origin

            else
                shift

        bow =
            Random.map2 Point
                (offset options gain (bowing * maxRandomnessOffset * (b.y - a.y) / 200))
                (offset options gain (bowing * maxRandomnessOffset * (a.x - b.x) / 200))

        path diverge bend start control1 control2 end =
            [ MoveTo (Point.add a start)
            , CurveTo
                { x = bend.x + a.x + (b.x - a.x) * diverge + control1.x
                , y = bend.y + a.y + (b.y - a.y) * diverge + control1.y
                }
                { x = bend.x + a.x + 2 * (b.x - a.x) * diverge + control2.x
                , y = bend.y + a.y + 2 * (b.y - a.y) * diverge + control2.y
                }
                (Point.add b end)
            ]
    in
    Random.map (\value -> path (0.2 + value * 0.2)) Random.roughjs
        |> Random.with bow
        |> Random.with vertexShift
        |> Random.with shift
        |> Random.with shift
        |> Random.with vertexShift


doubleLine : Options -> Point -> Point -> Random (List Op)
doubleLine options a b =
    if options.multiStroke then
        Random.map2 (++) (line options False a b) (line options True a b)

    else
        line options False a b


linearOps : Options -> List Point -> Random (List Op)
linearOps options points =
    concat (List.map2 (doubleLine options) points (List.drop 1 points))


concat : List (Random (List a)) -> Random (List a)
concat parts seed =
    let
        collect rest found current =
            case rest of
                [] ->
                    ( List.concat (List.reverse found), current )

                part :: others ->
                    let
                        ( items, next ) =
                            part current
                    in
                    collect others (items :: found) next
    in
    collect parts [] seed


curveOps : Options -> List Point -> Random (List Op)
curveOps options points =
    let
        first =
            curveWithOffset options points (1 * (1 + options.roughness * 0.2))
    in
    if options.multiStroke then
        let
            -- The second stroke has a generator of its own.
            ( second, _ ) =
                curveWithOffset options points (1.5 * (1 + options.roughness * 0.22)) (options.seed + 1)
        in
        Random.map (\ops -> ops ++ second) first

    else
        first


curveWithOffset : Options -> List Point -> Float -> Random (List Op)
curveWithOffset options points reach =
    let
        -- The first and the last point count twice.
        doubled =
            List.take 1 points ++ points ++ List.drop (List.length points - 1) points
    in
    concat (List.map (jitter options reach >> Random.map List.singleton) doubled)
        |> Random.map splineOps


solidFill : Options -> List Point -> Random (List Op)
solidFill options points =
    concat (List.map (jitter options maxRandomnessOffset >> Random.map List.singleton) points)
        |> Random.map
            (\corners ->
                case corners of
                    first :: others ->
                        MoveTo first :: List.map LineTo others

                    [] ->
                        []
            )


{-| A curve through all but the first and the last point.
-}
splineOps : List Point -> List Op
splineOps points =
    let
        s =
            1 - curveTightness

        curves rest =
            case rest of
                previous :: ((point :: next :: afterNext :: _) as others) ->
                    CurveTo
                        { x = point.x + (s * next.x - s * previous.x) / 6
                        , y = point.y + (s * next.y - s * previous.y) / 6
                        }
                        { x = next.x + (s * point.x - s * afterNext.x) / 6
                        , y = next.y + (s * point.y - s * afterNext.y) / 6
                        }
                        next
                        :: curves others

                _ ->
                    []
    in
    List.map MoveTo (List.take 1 (List.drop 1 points)) ++ curves points


mergeShape : List Op -> List Op
mergeShape ops =
    let
        isDrawn op =
            case op of
                MoveTo _ ->
                    False

                _ ->
                    True
    in
    List.take 1 ops ++ List.filter isDrawn (List.drop 1 ops)
