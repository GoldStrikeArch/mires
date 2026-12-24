module Value exposing (Value(..))

{-| The plain values of a document. The fields of an object keep their insertion order.
-}

import Array exposing (Array)


type Value
    = Undefined
    | Null
    | Boolean Bool
    | Number Float
    | Text String
    | List (Array Value)
    | Object (List ( String, Value ))
