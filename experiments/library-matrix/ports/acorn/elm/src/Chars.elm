module Chars exposing
    ( digitValue
    , hasLineBreak
    , isDecimalDigit
    , isIdentifierChar
    , isIdentifierStart
    , isNewLine
    , isWhiteSpace
    , lineEnd
    , nextLineBreak
    , spaceEnd
    , stringLiteralEnd
    )

{-| Character classes, and the scans that acorn does with regular expressions to look ahead of the
current token.
-}

import Array exposing (Array)
import Text
import UnicodeTables


isNewLine : Int -> Bool
isNewLine code =
    code == 0x0A || code == 0x0D || code == 0x2028 || code == 0x2029


{-| Whether `\s` in a JavaScript regular expression matches the character.
-}
isWhiteSpace : Int -> Bool
isWhiteSpace code =
    if code < 0xA0 then
        code == 0x20 || code >= 0x09 && code <= 0x0D

    else
        (code == 0xA0)
            || (code == 0x1680)
            || (code >= 0x2000 && code <= 0x200A)
            || (code == 0x2028)
            || (code == 0x2029)
            || (code == 0x202F)
            || (code == 0x205F)
            || (code == 0x3000)
            || (code == 0xFEFF)


isDecimalDigit : Int -> Bool
isDecimalDigit code =
    code >= 0x30 && code <= 0x39


{-| The value of a digit or letter, or 36 for other characters.
-}
digitValue : Int -> Int
digitValue code =
    if code >= 0x61 && code <= 0x7A then
        code - 0x57

    else if code >= 0x41 && code <= 0x5A then
        code - 0x37

    else if isDecimalDigit code then
        code - 0x30

    else
        36



-- IDENTIFIERS


{-| ES5 has no astral identifiers.
-}
isIdentifierStart : Bool -> Int -> Bool
isIdentifierStart astral code =
    if code < 0x80 then
        (code >= 0x61 && code <= 0x7A) || (code >= 0x41 && code <= 0x5A) || code == 0x24 || code == 0x5F

    else if code <= 0xFFFF then
        isInRanges code UnicodeTables.identifierStart 0 (Array.length UnicodeTables.identifierStart)

    else
        astral && isInAstralSet code 0x00010000 UnicodeTables.astralIdentifierStartCodes


isIdentifierChar : Bool -> Int -> Bool
isIdentifierChar astral code =
    if code < 0x80 then
        (code >= 0x61 && code <= 0x7A)
            || (code >= 0x41 && code <= 0x5A)
            || (code >= 0x30 && code <= 0x39)
            || (code == 0x24)
            || (code == 0x5F)

    else if code <= 0xFFFF then
        isInRanges code UnicodeTables.identifierPart 0 (Array.length UnicodeTables.identifierPart)

    else
        astral
            && (isInAstralSet code 0x00010000 UnicodeTables.astralIdentifierStartCodes
                    || isInAstralSet code 0x00010000 UnicodeTables.astralIdentifierCodes
               )


isInRanges : Int -> Array ( Int, Int ) -> Int -> Int -> Bool
isInRanges code ranges low high =
    if low >= high then
        False

    else
        let
            middle =
                (low + high) // 2
        in
        case Array.get middle ranges of
            Just ( first, last ) ->
                if code < first then
                    isInRanges code ranges low middle

                else if code > last then
                    isInRanges code ranges (middle + 1) high

                else
                    True

            Nothing ->
                False


{-| Linear in the character, like acorn's: astral identifiers are assumed to be rare.
-}
isInAstralSet : Int -> Int -> List Int -> Bool
isInAstralSet code pos set =
    case set of
        gap :: size :: rest ->
            if pos + gap > code then
                False

            else if pos + gap + size >= code then
                True

            else
                isInAstralSet code (pos + gap + size) rest

        _ ->
            False



-- LINES


hasLineBreak : Int -> Int -> String -> Bool
hasLineBreak start end text =
    start < end && String.any (Char.toCode >> isNewLine) (String.slice start end text)


{-| The offset after the first line break between the offsets. CRLF is one break.
-}
nextLineBreak : Int -> Int -> String -> Maybe Int
nextLineBreak index end text =
    if index >= end then
        Nothing

    else
        let
            code =
                Text.charAt index text
        in
        if code == 0x0D && index + 1 < end && Text.isAt (index + 1) "\n" text then
            Just (index + 2)

        else if isNewLine code then
            Just (index + 1)

        else
            nextLineBreak (index + Text.width code) end text


lineEnd : Int -> String -> Int
lineEnd index text =
    let
        code =
            Text.charAt index text
    in
    if code == Text.endOfText || isNewLine code then
        index

    else
        lineEnd (index + Text.width code) text



-- LOOKING AHEAD


{-| The end of the white space and comments at the index. HTML-like comments exist only in scripts.
-}
spaceEnd : Bool -> Int -> String -> Int
spaceEnd inModule index text =
    let
        code =
            Text.charAt index text
    in
    if code == 0x2F then
        case String.slice index (index + 2) text of
            "//" ->
                spaceEnd inModule (lineEnd (index + 2) text) text

            "/*" ->
                case Text.find "*/" (index + 2) text of
                    Just end ->
                        spaceEnd inModule (end + 2) text

                    Nothing ->
                        index

            _ ->
                index

    else if code == 0x3C && not inModule && Text.startsWithAt index "<!--" text then
        spaceEnd inModule (lineEnd (index + 4) text) text

    else if not inModule && isNewLine code then
        spaceEnd inModule (closingCommentEnd (whiteSpaceEnd index text) text) text

    else if isWhiteSpace code then
        spaceEnd inModule (index + 1) text

    else
        index


{-| The end of a `-->` comment after a line break, or the index.
-}
closingCommentEnd : Int -> String -> Int
closingCommentEnd index text =
    let
        arrow =
            if Text.isAt index ":" text then
                index + 1

            else
                index
    in
    if Text.startsWithAt arrow "-->" text then
        lineEnd (arrow + 3) text

    else
        index


whiteSpaceEnd : Int -> String -> Int
whiteSpaceEnd index text =
    if isWhiteSpace (Text.charAt index text) then
        whiteSpaceEnd (index + 1) text

    else
        index


{-| The end of the string literal at the index.
-}
stringLiteralEnd : Int -> String -> Maybe Int
stringLiteralEnd index text =
    let
        quote =
            String.slice index (index + 1) text
    in
    if quote == "\"" || quote == "'" then
        closingQuoteEnd quote (index + 1) text

    else
        Nothing


closingQuoteEnd : String -> Int -> String -> Maybe Int
closingQuoteEnd quote index text =
    let
        char =
            String.slice index (index + 1) text
    in
    if char == "" then
        Nothing

    else if char == quote then
        Just (index + 1)

    else if char == "\\" then
        closingQuoteEnd quote (index + 2) text

    else
        closingQuoteEnd quote (index + 1) text
