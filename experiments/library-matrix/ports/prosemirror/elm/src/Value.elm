module Value exposing (Attrs, Value(..), decoder, encode, encodeAttrs, typeName)

{-| The values of attributes. All numbers of the program are integers.
-}

import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Named exposing (Named)


type Value
    = Null
    | Bool Bool
    | Number Int
    | String String


{-| Attributes in the order of their declaration.
-}
type alias Attrs =
    Named Value


{-| The name that `AttributeSpec.validate` uses for the type of a value.
-}
typeName : Value -> String
typeName value =
    case value of
        Null ->
            "null"

        Bool _ ->
            "boolean"

        Number _ ->
            "number"

        String _ ->
            "string"


encode : Value -> Encode.Value
encode value =
    case value of
        Null ->
            Encode.null

        Bool bool ->
            Encode.bool bool

        Number number ->
            Encode.int number

        String string ->
            Encode.string string


encodeAttrs : Attrs -> Encode.Value
encodeAttrs attrs =
    Encode.object (Named.toList (Named.map (\_ -> encode) attrs))


decoder : Decoder Value
decoder =
    Decode.oneOf
        [ Decode.map Number Decode.int
        , Decode.map String Decode.string
        , Decode.map Bool Decode.bool
        , Decode.null Null
        ]
