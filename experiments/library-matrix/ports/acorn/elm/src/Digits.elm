module Digits exposing (Digits(..), readInt, toDecimal)

{-| Reading the digits of numbers and escapes.
-}

import Chars
import State exposing (Config, Failure)
import Text


type Digits
    = Exactly Int
    | AsManyAsThereAre
      -- With leading zeros that may make the number an octal one, where separators are not allowed.
    | MaybeLegacyOctal


{-| Reads digits of the radix. There is no value if there are none, or too few.
-}
readInt : Config -> Int -> Digits -> Int -> Result Failure { pos : Int, value : Maybe Float }
readInt { ecmaVersion, source } radix digits start =
    let
        isLegacyOctal =
            digits == MaybeLegacyOctal && Text.isAt start "0" source
    in
    case digits of
        Exactly length ->
            if length <= 0 then
                Ok { pos = start, value = Nothing }

            else
                Ok (readExactly source radix (start + length) start 0)

        _ ->
            readSeparated
                { source = source, radix = radix, start = start, isLegacyOctal = isLegacyOctal, allowSeparators = ecmaVersion >= 12 }
                False
                start
                0


readExactly : String -> Int -> Int -> Int -> Float -> { pos : Int, value : Maybe Float }
readExactly source radix end pos total =
    if pos == end then
        { pos = pos, value = Just total }

    else
        let
            digit =
                Chars.digitValue (Text.charAt pos source)
        in
        if digit >= radix then
            { pos = pos, value = Nothing }

        else
            readExactly source radix end (pos + 1) (total * toFloat radix + toFloat digit)


readSeparated :
    { source : String, radix : Int, start : Int, isLegacyOctal : Bool, allowSeparators : Bool }
    -> Bool
    -> Int
    -> Float
    -> Result Failure { pos : Int, value : Maybe Float }
readSeparated info afterSeparator pos total =
    let
        code =
            Text.charAt pos info.source

        digit =
            Chars.digitValue code
    in
    if digit < info.radix then
        readSeparated info False (pos + 1) (total * toFloat info.radix + toFloat digit)

    else if code == 0x5F && info.allowSeparators then
        if info.isLegacyOctal then
            Err (Failure pos pos "Numeric separator is not allowed in legacy octal numeric literals")

        else if afterSeparator then
            Err (Failure pos pos "Numeric separator must be exactly one underscore")

        else if pos == info.start then
            Err (Failure pos pos "Numeric separator is not allowed at the first of digits")

        else
            readSeparated info True (pos + 1) total

    else if afterSeparator then
        Err (Failure pos (pos - 1) "Numeric separator is not allowed at the last of digits")

    else if pos == info.start then
        Ok { pos = pos, value = Nothing }

    else
        Ok { pos = pos, value = Just total }


{-| The decimal digits of a whole number of any size, which Elm's numbers cannot hold. It is kept as
seven decimal digits per item, the lowest first.
-}
toDecimal : Int -> String -> String
toDecimal radix digits =
    let
        append char limbs =
            multiplyAdd radix (Chars.digitValue (Char.toCode char)) limbs
    in
    case List.reverse (String.foldl append [] digits) of
        [] ->
            "0"

        highest :: others ->
            String.concat (String.fromInt highest :: List.map (String.fromInt >> String.padLeft 7 '0') others)


multiplyAdd : Int -> Int -> List Int -> List Int
multiplyAdd factor carry limbs =
    let
        step limb ( done, rest ) =
            let
                value =
                    limb * factor + rest
            in
            ( modBy 10000000 value :: done, value // 10000000 )

        ( reversed, last ) =
            List.foldl step ( [], carry ) limbs
    in
    if last == 0 then
        List.reverse reversed

    else
        List.reverse (last :: reversed)
