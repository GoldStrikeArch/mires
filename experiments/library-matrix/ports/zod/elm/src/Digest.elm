module Digest exposing (code, issues, mix, value)

{-| The hashes of the output.
-}

import Bitwise
import Issue exposing (Details(..), PathKey(..), ZodIssue(..))
import Json.Encode as Encode
import Value exposing (Value)


{-| `Math.imul(hash ^ word, 16777619)`. Elm's own product is a double, so the high half is multiplied apart.
-}
mix : Int -> Int -> Int
mix word hash =
    let
        mixed =
            Bitwise.xor hash word

        low =
            Bitwise.and 0xFFFF mixed * 16777619

        high =
            Bitwise.and 0xFFFF (Bitwise.shiftRightZfBy 16 mixed * 16777619)
    in
    Bitwise.or 0 (low + Bitwise.shiftLeftBy 16 high)


text : String -> Int -> Int
text string hash =
    let
        length =
            String.length string
    in
    if length == 0 then
        mix 0 hash

    else
        mix length hash
            |> mix (codeUnit 0 string)
            |> mix (codeUnit (length // 2) string)
            |> mix (codeUnit (length - 1) string)


{-| `charCodeAt`. Elm reads the first half of a surrogate pair as a character with what follows it, so a lone one is read
from its JSON escape.
-}
codeUnit : Int -> String -> Int
codeUnit index string =
    let
        unit =
            String.slice index (index + 1) string
    in
    case String.uncons unit of
        Just ( char, _ ) ->
            if String.fromChar char == unit then
                Char.toCode char

            else
                Encode.encode 0 (Encode.string unit) |> String.slice 3 7 |> String.foldl hexDigit 0

        Nothing ->
            0


hexDigit : Char -> Int -> Int
hexDigit char total =
    if Char.isDigit char then
        total * 16 + Char.toCode char - Char.toCode '0'

    else
        total * 16 + Char.toCode (Char.toLower char) - Char.toCode 'a' + 10


{-| A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits.
-}
number : Float -> Int -> Int
number float hash =
    let
        low =
            float - toFloat (floor (float / 2147483648)) * 2147483648

        whole =
            floor low
    in
    hash |> mix whole |> mix (floor ((low - toFloat whole) * 1024))


value : Value -> Value -> Int -> Int
value undefined current hash =
    case Value.view undefined current of
        Value.Undefined ->
            mix 1 hash

        Value.Null ->
            mix 2 hash

        Value.Boolean False ->
            mix 3 hash

        Value.Boolean True ->
            mix 4 hash

        Value.Number float ->
            mix 5 hash |> number float

        Value.Text string ->
            mix 6 hash |> text string

        Value.Items items ->
            List.foldl (value undefined) (mix 7 hash |> mix (List.length items)) items

        Value.Fields fields ->
            List.foldl (\( key, item ) -> text key >> value undefined item) (mix 8 hash |> mix (List.length fields)) fields

        Value.Function ->
            mix 8 hash |> mix 0


issues : List ZodIssue -> Int -> Int
issues list hash =
    List.foldl issue (mix (List.length list) hash) list


issue : ZodIssue -> Int -> Int
issue (ZodIssue { details, path, message }) hash =
    let
        key pathKey =
            case pathKey of
                Index index ->
                    mix index

                Name name ->
                    text name

        described =
            List.foldl key (text (code details) hash |> mix (List.length path)) path |> text message
    in
    case details of
        InvalidUnion errors ->
            List.foldl issues described errors

        InvalidKey nested ->
            issues nested described

        _ ->
            described


code : Details -> String
code details =
    case details of
        InvalidType _ ->
            "invalid_type"

        InvalidValue _ ->
            "invalid_value"

        TooBig _ ->
            "too_big"

        TooSmall _ ->
            "too_small"

        InvalidFormat _ ->
            "invalid_format"

        NotMultipleOf _ ->
            "not_multiple_of"

        UnrecognizedKeys _ ->
            "unrecognized_keys"

        InvalidKey _ ->
            "invalid_key"

        InvalidUnion _ ->
            "invalid_union"

        NoMatchingDiscriminator _ _ ->
            "invalid_union"

        Custom ->
            "custom"
