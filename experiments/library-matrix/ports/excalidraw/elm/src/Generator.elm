module Generator exposing (Drawing, backgroundColor, drawing, roundnessOf)

{-| The elements that a person draws: boxes, closed and open lines, arrows and pencil strokes.
-}

import Element exposing (Kind(..), Properties, Roundness(..), StrokeStyle(..))
import Point exposing (Point)
import Random exposing (Random)


type alias Drawing =
    { kind : Kind, properties : Properties }


backgroundColor : Random String
backgroundColor =
    Random.pick "transparent" [ "#a5d8ff", "#ffec99", "#b2f2bb80", "#ffffff00" ]


roundnessOf : Kind -> Roundness
roundnessOf kind =
    if kind == Rectangle then
        Adaptive

    else
        Proportional


type alias Geometry =
    { width : Float, height : Float, points : List Point }


drawing : Float -> Random Drawing
drawing spread =
    Random.pick Rectangle [ Rectangle, Diamond, Ellipse, Line, Line, Arrow, Freedraw ]
        |> Random.andThen (\kind -> Random.map (Drawing kind) (properties spread kind))


properties : Float -> Kind -> Random Properties
properties spread kind =
    let
        build x y angle color strokeWidth strokeStyle roughness roundness { width, height, points } =
            { x = x
            , y = y
            , width = width
            , height = height
            , angle = angle
            , backgroundColor = color
            , strokeWidth = strokeWidth
            , strokeStyle = strokeStyle
            , roughness = roughness
            , roundness = roundness
            , points = points
            }

        coordinate =
            Random.map (\value -> value * spread) Random.mulberry

        angleIf isRotated =
            if isRotated then
                Random.map (\value -> value * pi * 2) Random.mulberry

            else
                Random.succeed 0

        roundnessIf isRound =
            if isRound then
                roundnessOf kind

            else
                Sharp
    in
    Random.succeed build
        |> Random.with coordinate
        |> Random.with coordinate
        |> Random.with (Random.andThen angleIf (Random.isOneIn 3))
        |> Random.with backgroundColor
        |> Random.with (Random.map ((+) 1) (Random.below 3))
        |> Random.with (Random.pick Solid [ Dashed, Dotted ])
        |> Random.with (Random.below 3)
        |> Random.with (Random.map roundnessIf (Random.isOneIn 2))
        |> Random.with (geometry kind)


geometry : Kind -> Random Geometry
geometry kind =
    let
        ofPoints points =
            let
                ( width, height ) =
                    Element.sizeOf points
            in
            { width = width, height = height, points = points }

        side =
            Random.map (\value -> 10 + value * 190) Random.mulberry
    in
    case kind of
        Line ->
            Random.isOneIn 2
                |> Random.andThen
                    (\isClosed ->
                        if isClosed then
                            Random.andThen (\more -> path (3 + more) 160 True) (Random.below 4)

                        else
                            Random.andThen (\more -> path (2 + more) 160 False) (Random.below 4)
                    )
                |> Random.map ofPoints

        Arrow ->
            Random.below 3
                |> Random.andThen (\more -> path (2 + more) 240 False)
                |> Random.map ofPoints

        Freedraw ->
            Random.map2 Tuple.pair (Random.below 24) (Random.isOneIn 2)
                |> Random.andThen (\( more, isClosed ) -> path (8 + more) 24 isClosed)
                |> Random.map ofPoints

        _ ->
            Random.map2 (\width height -> { width = width, height = height, points = [] }) side side


path : Int -> Float -> Bool -> Random (List Point)
path count reach isClosed =
    let
        shift =
            Random.map (\value -> (value - 0.5) * reach) Random.mulberry

        walk step ( last, points ) =
            let
                next =
                    Point.add last step
            in
            ( next, next :: points )

        finish steps =
            let
                ( _, points ) =
                    List.foldl walk ( Point.origin, [ Point.origin ] ) steps
            in
            if isClosed then
                List.reverse (Point.origin :: points)

            else
                List.reverse points
    in
    Random.map finish (Random.repeat (count - 1) (Random.map2 Point shift shift))
