module Program.Record exposing (Record, add, addAll, addBool, addText, start)

{-| A running hash. Integers are 32 bits wide and wrap around.
-}

import Bitwise
import Input.Utf16 as Utf16


type alias Record =
    Int


start : Record
start =
    17


add : Int -> Record -> Record
add value hash =
    Bitwise.or 0 (hash * 31 + value)


addAll : List Int -> Record -> Record
addAll values hash =
    List.foldl add hash values


addBool : Bool -> Record -> Record
addBool value =
    add
        (if value then
            1

         else
            0
        )


addText : String -> Record -> Record
addText text =
    addAll (Utf16.units text)
