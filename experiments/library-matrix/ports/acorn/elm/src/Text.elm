module Text exposing (charAt, endOfText, find, fromCode, isAt, startsWithAt, unitAt, units, width)

{-| Reading a string at an offset. Offsets count UTF-16 units, as in JavaScript.

`Char` cannot hold a lone surrogate, and `String.uncons` joins one with whatever follows, so characters
are read as code points here and the ambiguous ones are told apart by their JSON.

-}

import Json.Encode


{-| What `charAt` gives for the end of the text.
-}
endOfText : Int
endOfText =
    -1


{-| The code point at the index. A lone surrogate counts as one.
-}
charAt : Int -> String -> Int
charAt index text =
    let
        pair =
            String.slice index (index + 2) text
    in
    case String.uncons pair of
        Just ( char, rest ) ->
            let
                code =
                    Char.toCode char
            in
            -- The least that a surrogate with another unit behind it can give is 0x2400.
            if code < 0x2400 || rest /= "" then
                code

            else
                withoutPartner pair code

        Nothing ->
            endOfText


{-| JSON escapes lone surrogates, and no other character that gets here.
-}
withoutPartner : String -> Int -> Int
withoutPartner text code =
    let
        json =
            Json.Encode.encode 0 (Json.Encode.string text)
    in
    if String.startsWith "\"\\u" json then
        String.foldl (\digit value -> value * 16 + hexValue digit) 0 (String.slice 3 7 json)

    else
        code


hexValue : Char -> Int
hexValue digit =
    if Char.isDigit digit then
        Char.toCode digit - 0x30

    else
        Char.toCode digit - 0x57


{-| The UTF-16 unit at the index.
-}
unitAt : Int -> String -> Int
unitAt index text =
    let
        code =
            charAt index text
    in
    if code > 0xFFFF then
        lead code

    else
        code


lead : Int -> Int
lead code =
    0xD800 + (code - 0x00010000) // 0x0400


{-| The units of a character that `String.foldl` gives.
-}
units : Char -> List Int
units char =
    let
        code =
            Char.toCode char
    in
    if code < 0x2400 then
        [ code ]

    else
        let
            text =
                String.fromChar char
        in
        case String.length text of
            1 ->
                [ code ]

            2 ->
                [ unitAt 0 text, unitAt 1 text ]

            _ ->
                -- A lead surrogate at the end of the string.
                [ unitAt 0 text ]


{-| The number of units of a character. The end of the text counts as one.
-}
width : Int -> Int
width code =
    if code > 0xFFFF then
        2

    else
        1


fromCode : Int -> String
fromCode code =
    String.fromChar (Char.fromCode code)


isAt : Int -> String -> String -> Bool
isAt index char text =
    String.slice index (index + 1) text == char


startsWithAt : Int -> String -> String -> Bool
startsWithAt index prefix text =
    String.slice index (index + String.length prefix) text == prefix


{-| The index of the first occurrence from the index on. `String.indexes` would find all of them.
-}
find : String -> Int -> String -> Maybe Int
find part index text =
    if startsWithAt index part text then
        Just index

    else if index >= String.length text then
        Nothing

    else
        find part (index + 1) text
