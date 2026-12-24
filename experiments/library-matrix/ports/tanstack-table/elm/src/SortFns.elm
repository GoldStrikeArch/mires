module SortFns exposing (compareByColumn)

{-| The built-in sorting functions, in ascending order. An order is negative, 0 or positive.
-}

import Cell exposing (Cell(..))
import Row exposing (Column, SortFn(..), Store)


compareText : String -> String -> Int
compareText a b =
    case compare a b of
        LT ->
            -1

        EQ ->
            0

        GT ->
            1


compareNumber : Float -> Float -> Int
compareNumber a b =
    if a - b > 0 then
        1

    else if a - b < 0 then
        -1

    else if a == b then
        0

    else
        -1


compareBasic : Cell -> Cell -> Int
compareBasic a b =
    case a of
        Number numberA ->
            case b of
                Number numberB ->
                    compareNumber numberA numberB

                _ ->
                    -1

        Text textA ->
            case b of
                Text textB ->
                    compareText textA textB

                _ ->
                    -1

        _ ->
            case b of
                Undefined ->
                    0

                _ ->
                    -1


{-| The text to sort a value by, empty for a value that is neither a text nor a finite number.
-}
sortableText : Cell -> String
sortableText cell =
    case cell of
        Text text ->
            text

        Number number ->
            if isNaN number || isInfinite number then
                ""

            else
                String.fromFloat number

        _ ->
            ""


isDigit : Int -> Bool
isDigit code =
    code >= 48 && code <= 57


foldCase : Bool -> Int -> Int
foldCase ignoreCase code =
    if ignoreCase && code > 64 && code < 91 then
        code + 32

    else
        code


{-| What the character before the current ones was; both texts are at the same kind.
-}
type Previous
    = Start
    | Digit
    | Other


{-| Compares runs of digits as numbers and the other characters one by one. Elm strings have no
access by index, so the rests of both texts stand for the original's two indices.
-}
compareChunks : Bool -> String -> String -> Previous -> String -> String -> Int
compareChunks ignoreCase a b previous restA restB =
    case String.uncons restA of
        Nothing ->
            countRemainingChunks previous restA - countRemainingChunks previous restB

        Just ( charA, tailA ) ->
            case String.uncons restB of
                Nothing ->
                    countRemainingChunks previous restA - countRemainingChunks previous restB

                Just ( charB, tailB ) ->
                    let
                        codeA =
                            Char.toCode charA

                        codeB =
                            Char.toCode charB
                    in
                    if isDigit codeA then
                        if isDigit codeB then
                            let
                                runA =
                                    scanDigits restA (toFloat (codeA - 48)) tailA

                                runB =
                                    scanDigits restB (toFloat (codeB - 48)) tailB

                                order =
                                    compareNumber runA.number runB.number
                            in
                            if order == 0 then
                                compareChunks ignoreCase a b Digit runA.rest runB.rest

                            else
                                order

                        else
                            case previous of
                                Start ->
                                    1

                                _ ->
                                    -1

                    else if codeA - codeB == 0 && codeA /= 931 then
                        compareChunks ignoreCase a b Other tailA tailB

                    else if isDigit codeB then
                        case previous of
                            Start ->
                                -1

                            _ ->
                                1

                    else if ignoreCase && (codeA > 127 || codeB > 127) then
                        let
                            lowerA =
                                String.toLower a

                            lowerB =
                                String.toLower b
                        in
                        compareChunks False lowerA lowerB Start lowerA lowerB

                    else
                        let
                            difference =
                                foldCase ignoreCase codeA - foldCase ignoreCase codeB
                        in
                        if difference == 0 then
                            compareChunks ignoreCase a b Other tailA tailB

                        else
                            difference


{-| Reads the rest of a run of digits of `text`.
-}
scanDigits : String -> Float -> String -> { number : Float, rest : String }
scanDigits text number rest =
    case String.uncons rest of
        Just ( char, tail ) ->
            let
                code =
                    Char.toCode char
            in
            if isDigit code then
                scanDigits text (number * 10 + toFloat (code - 48)) tail

            else
                { number = parseDigits text number rest, rest = rest }

        Nothing ->
            { number = parseDigits text number rest, rest = rest }


{-| Parses a run again whose value is too large to add up exactly.
-}
parseDigits : String -> Float -> String -> Float
parseDigits text number rest =
    if number >= 1.0e15 then
        String.left (String.length text - String.length rest) text
            |> String.toFloat
            |> Maybe.withDefault number

    else
        number


countRemainingChunks : Previous -> String -> Int
countRemainingChunks previous rest =
    case previous of
        Start ->
            -- The first character always starts a chunk.
            case String.uncons rest of
                Just ( char, tail ) ->
                    countChunks 1 (isDigit (Char.toCode char)) tail

                Nothing ->
                    0

        Digit ->
            countChunks 0 True rest

        Other ->
            countChunks 0 False rest


countChunks : Int -> Bool -> String -> Int
countChunks count wasDigit rest =
    case String.uncons rest of
        Just ( char, tail ) ->
            if isDigit (Char.toCode char) then
                if not wasDigit then
                    countChunks (count + 1) True tail

                else if count == 0 then
                    1

                else
                    countChunks count True tail

            else if wasDigit then
                countChunks (count + 1) False tail

            else if count == 0 then
                1

            else
                countChunks count False tail

        Nothing ->
            count


isSafeIndex : Float -> Bool
isSafeIndex number =
    number >= 0 && number <= 9007199254740991 && number - toFloat (floor number) == 0


compareAlphanumeric : Cell -> Cell -> Int
compareAlphanumeric a b =
    case a of
        Number numberA ->
            case b of
                Number numberB ->
                    if isSafeIndex numberA && isSafeIndex numberB then
                        compareNumber numberA numberB

                    else
                        compareChunkTexts (sortableText a) (sortableText b)

                _ ->
                    compareChunkTexts (sortableText a) (sortableText b)

        _ ->
            compareChunkTexts (sortableText a) (sortableText b)


compareChunkTexts : String -> String -> Int
compareChunkTexts a b =
    compareChunks True a b Start a b


{-| Compares two rows by a column with the column's sorting function.
-}
compareByColumn : Column -> Int -> Int -> Store -> ( Int, Store )
compareByColumn column rowA rowB store =
    let
        ( a, storeA ) =
            Row.getValue column rowA store

        ( b, storeB ) =
            Row.getValue column rowB storeA
    in
    ( case column.sortFn of
        SortText ->
            compareText (String.toLower (sortableText a)) (String.toLower (sortableText b))

        SortAlphanumeric ->
            compareAlphanumeric a b

        SortBasic ->
            compareBasic a b
    , storeB
    )
