module Error exposing (Error(..), message)

{-| What the operations of the library report when the input makes them impossible.
-}


type Error
    = RangeError String
    | ReplaceError String -- The content of a replacement does not fit. A step reports it as a failure.
    | ValidationError String -- An attribute value of the wrong type.
    | TransformError String -- A step that had to apply has failed.


message : Error -> String
message error =
    case error of
        RangeError text ->
            text

        ReplaceError text ->
            text

        ValidationError text ->
            text

        TransformError text ->
            text
