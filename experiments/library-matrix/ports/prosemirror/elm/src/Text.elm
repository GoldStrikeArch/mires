module Text exposing (commonPrefix, commonSuffix, foldUnits, isLowSurrogateAt, newlineOffsets, quote)

{-| Strings as UTF-16 units, which the positions of a document count.

Elm strings are JavaScript strings: `String.length` and `String.slice` count units. Only the functions
that go over characters decode pairs, and elm/core decodes a high surrogate together with whatever
comes after it, or with nothing at the end of the string.

-}

import Json.Encode as Encode


{-| Folds over the units. The last one can be half of a pair, as messages quote the start of a text;
other lone surrogates do not occur.
-}
foldUnits : (Int -> a -> a) -> a -> String -> a
foldUnits step initial text =
    let
        last =
            String.right 1 text
    in
    if isHighSurrogate last then
        step (highSurrogate last) (foldPairs step initial (String.dropRight 1 text))

    else
        foldPairs step initial text


foldPairs : (Int -> a -> a) -> a -> String -> a
foldPairs step initial text =
    String.foldl
        (\char state ->
            let
                code =
                    Char.toCode char
            in
            if code < 0x00010000 then
                step code state

            else
                state
                    |> step (0xD800 + (code - 0x00010000) // 0x0400)
                    |> step (0xDC00 + modBy 0x0400 code)
        )
        initial
        text


{-| The code of a high surrogate, read from the pair that it makes with the first low one.
-}
highSurrogate : String -> Int
highSurrogate unit =
    case String.uncons (unit ++ String.fromChar (Char.fromCode 0xDC00)) of
        Just ( pair, _ ) ->
            0xD800 + (Char.toCode pair - 0x00010000) // 0x0400

        Nothing ->
            0


unitAt : Int -> String -> String
unitAt index text =
    String.slice index (index + 1) text


{-| Strings compare by their units.
-}
isHighSurrogate : String -> Bool
isHighSurrogate unit =
    unit >= "\u{D800}" && unit < "\u{DC00}"


isLowSurrogate : String -> Bool
isLowSurrogate unit =
    unit >= "\u{DC00}" && unit < "\u{E000}"


isLowSurrogateAt : Int -> String -> Bool
isLowSurrogateAt index text =
    isLowSurrogate (unitAt index text)


{-| Counts the units that two texts start with, without half of a pair.
-}
commonPrefix : String -> String -> Int
commonPrefix a b =
    let
        shorter =
            min (String.length a) (String.length b)

        count same =
            if same < shorter && unitAt same a == unitAt same b then
                count (same + 1)

            else
                same

        length =
            count 0
    in
    if length < shorter && isHighSurrogate (unitAt (length - 1) a) && isLowSurrogateAt length a then
        length - 1

    else
        length


{-| Counts the units that two texts end with, without half of a pair.
-}
commonSuffix : String -> String -> Int
commonSuffix a b =
    let
        ( endA, endB ) =
            ( String.length a, String.length b )

        shorter =
            min endA endB

        count same =
            if same < shorter && unitAt (endA - same - 1) a == unitAt (endB - same - 1) b then
                count (same + 1)

            else
                same

        length =
            count 0
    in
    if
        (length > 0 && length < shorter)
            && isHighSurrogate (unitAt (endA - length - 1) a)
            && isLowSurrogateAt (endA - length) a
    then
        length - 1

    else
        length


{-| Where the line feeds and carriage returns are.
-}
newlineOffsets : String -> List Int
newlineOffsets text =
    List.sort (String.indexes "\n" text ++ String.indexes "\u{000D}" text)


{-| The text as a JSON string.
-}
quote : String -> String
quote text =
    Encode.encode 0 (Encode.string text)
