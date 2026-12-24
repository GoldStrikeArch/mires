module Cell exposing (Cell(..), at, slots, toNumber, toText)

import Array exposing (Array)


{-| The value of a cell. `Unset` marks a cache slot that has not been filled yet and never leaves
the caches.
-}
type Cell
    = Unset
    | Undefined
    | Text String
    | Number Float


{-| A cache with one empty slot per column.
-}
slots : Int -> Array Cell
slots count =
    Array.repeat count Unset


at : Int -> Array Cell -> Cell
at index cells =
    case Array.get index cells of
        Just cell ->
            cell

        Nothing ->
            Undefined


{-| `String(value)`
-}
toText : Cell -> String
toText cell =
    case cell of
        Text text ->
            text

        Number number ->
            String.fromFloat number

        _ ->
            "undefined"


{-| `Number(value)`, NaN for a value that is not a number.
-}
toNumber : Cell -> Float
toNumber cell =
    case cell of
        Number number ->
            number

        Text text ->
            Maybe.withDefault (0 / 0) (String.toFloat text)

        _ ->
            0 / 0
