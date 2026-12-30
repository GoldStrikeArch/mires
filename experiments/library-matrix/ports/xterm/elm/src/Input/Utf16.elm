module Input.Utf16 exposing (Decoder, codePoints, decode, start, units)

{-| Incremental decoder from UTF-16 chunks to code points. It keeps a surrogate that is cut from its
pair at the end of a chunk and drops byte order marks.
-}

import Char


{-| The surrogate that was cut.
-}
type Decoder
    = Decoder (Maybe Int)


start : Decoder
start =
    Decoder Nothing


byteOrderMark : Int
byteOrderMark =
    0xFEFF


isHighSurrogate : Int -> Bool
isHighSurrogate unit =
    unit >= 0xD800 && unit <= 0xDBFF


isLowSurrogate : Int -> Bool
isLowSurrogate unit =
    unit >= 0xDC00 && unit <= 0xDFFF


{-| The code units of a string. Elm's own traversals expect a partner for every surrogate, so a string is
split into single units, and a high surrogate gets a partner before it is read.
-}
units : String -> List Int
units text =
    List.map unitOf (String.split "" text)


unitOf : String -> Int
unitOf text =
    case String.uncons (text ++ "\u{DC00}") of
        Just ( char, _ ) ->
            let
                code =
                    Char.toCode char
            in
            if code > 0xFFFF then
                0xD800 + (code - 0x00010000) // 0x0400

            else
                code

        Nothing ->
            0


{-| Unpaired surrogates pass through.
-}
decode : Decoder -> List Int -> ( List Int, Decoder )
decode (Decoder interim) input =
    case ( interim, input ) of
        ( Just high, unit :: rest ) ->
            decodeFrom rest (addPair high unit [])

        ( Just _, [] ) ->
            ( [], Decoder interim )

        ( Nothing, _ ) ->
            decodeFrom input []


decodeFrom : List Int -> List Int -> ( List Int, Decoder )
decodeFrom input decoded =
    case input of
        [] ->
            ( List.reverse decoded, start )

        unit :: rest ->
            if isHighSurrogate unit then
                case rest of
                    second :: others ->
                        decodeFrom others (addPair unit second decoded)

                    [] ->
                        ( List.reverse decoded, Decoder (Just unit) )

            else if unit == byteOrderMark then
                decodeFrom rest decoded

            else
                decodeFrom rest (unit :: decoded)


addPair : Int -> Int -> List Int -> List Int
addPair high second decoded =
    if isLowSurrogate second then
        ((high - 0xD800) * 0x0400 + second - 0xDC00 + 0x00010000) :: decoded

    else
        second :: high :: decoded


{-| The code points of a whole string.
-}
codePoints : String -> List Int
codePoints text =
    case decode start (units text) of
        ( decoded, Decoder (Just unit) ) ->
            decoded ++ [ unit ]

        ( decoded, Decoder Nothing ) ->
            decoded
