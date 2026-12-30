module Generator exposing (Mix, Tile, item, layout, rowsFor, tile, value)

{-| The random tiles of program.mjs and their geometry.
-}

import Array exposing (Array)
import Model exposing (..)
import Numbers exposing (infinity)
import Random exposing (Generator, below)
import Sync exposing (DataGrid)


type alias Tile =
    { id : String, title : String, text : String, color : String, grid : Maybe DataGrid }


{-| What the items are like; `statics` and `variety` are percentages.
-}
type alias Mix =
    { prefix : String, statics : Int, variety : Int, wild : Bool, fractions : Bool }


titles : Array String
titles =
    Array.fromList [ "Revenue", "Größe", "売上", "Traffic 📈", "Обзор", "Errors & <alerts>", "Latency", "Café" ]


value : Generator String
value state =
    below 1000 state |> Tuple.mapFirst (\n -> "Value " ++ String.fromInt n)


tile : Mix -> Int -> Generator Tile
tile mix n state =
    let
        ( title, afterTitle ) =
            below (Array.length titles) state

        ( text, afterText ) =
            value afterTitle

        ( red, afterRed ) =
            below 256 afterText

        ( green, afterGreen ) =
            below 256 afterRed

        ( blue, afterBlue ) =
            below 256 afterGreen
    in
    ( { id = mix.prefix ++ String.fromInt n
      , title = Maybe.withDefault "" (Array.get title titles) ++ " " ++ String.fromInt n
      , text = text
      , color = "rgb(" ++ String.join ", " (List.map String.fromInt [ red, green, blue ]) ++ ")"
      , grid = Nothing
      }
    , afterBlue
    )


{-| About as many rows as a full grid of these tiles has.
-}
rowsFor : Int -> Int -> Int
rowsFor count cols =
    1 + count * 5 // cols


item : Mix -> Int -> Int -> String -> Generator Item
item mix cols rows i state =
    let
        ( w, afterW ) =
            below 4 state |> Tuple.mapFirst (\n -> min cols (1 + n))

        ( x, afterX ) =
            below (cols - w + 1) afterW

        ( y, afterY ) =
            below rows afterX

        ( h, afterH ) =
            below 3 afterY |> Tuple.mapFirst ((+) 1)

        ( static, afterStatic ) =
            below 100 afterH

        plain =
            newItem i (toFloat x) (toFloat y) (toFloat w) (toFloat h)

        ( variety, afterVariety ) =
            below 100 afterStatic
    in
    ( { plain | isStatic = static < mix.statics }, afterVariety )
        |> changeIf (variety < mix.variety) vary
        |> changeIf mix.wild (distort (toFloat cols))
        |> changeIf mix.fractions addFractions


changeIf : Bool -> (Item -> Generator Item) -> ( Item, Int ) -> ( Item, Int )
changeIf condition change ( current, state ) =
    if condition then
        change current state

    else
        ( current, state )


vary : Item -> Generator Item
vary current state =
    let
        limits =
            current.limits

        change n =
            case n of
                0 ->
                    { current | limits = { limits | minW = Just 2, maxW = Just 5 } }

                1 ->
                    { current | limits = { limits | minH = Just 2, maxH = Just 4 } }

                2 ->
                    { current | isDraggable = Just False }

                3 ->
                    { current | isResizable = Just False }

                4 ->
                    { current | handles = Just [ E, SW ] }

                5 ->
                    { current | constraints = [ SnapToGrid 2 1 ] }

                6 ->
                    { current | isBounded = Just False }

                _ ->
                    { current | isStatic = True, isDraggable = Just True }
    in
    below 8 state |> Tuple.mapFirst change


distort : Float -> Item -> Generator Item
distort cols current state =
    let
        limits =
            current.limits

        change n =
            case n of
                0 ->
                    { current | x = -3 }

                1 ->
                    { current | w = cols + 4 }

                2 ->
                    { current | y = infinity }

                3 ->
                    { current | h = 0 }

                4 ->
                    { current | x = 0 / 0, w = -infinity }

                5 ->
                    { current | limits = { limits | minW = Just 6, maxW = Just 3 } }

                6 ->
                    { current | y = -2, limits = { limits | maxH = Just 0 } }

                _ ->
                    current
    in
    below 8 state |> Tuple.mapFirst change


addFractions : Item -> Generator Item
addFractions current state =
    let
        quarter =
            below 4 >> Tuple.mapFirst (\n -> toFloat n / 4)

        ( x, afterX ) =
            quarter state

        ( y, afterY ) =
            quarter afterX

        ( h, afterH ) =
            quarter afterY
    in
    ( { current | x = current.x + x, y = current.y + y, h = current.h + h }, afterH )


layout : Mix -> Int -> List Tile -> Generator Layout
layout mix cols tiles state =
    let
        rows =
            rowsFor (List.length tiles) cols

        append { id } ( items, current ) =
            item mix cols rows id current |> Tuple.mapFirst (\next -> Array.push next items)
    in
    List.foldl append ( Array.empty, state ) tiles
