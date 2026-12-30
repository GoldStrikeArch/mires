module RegExp.Escapes exposing (characterEscape, digits, isLetter, isSyntaxCharacter, unicodeEscape)

{-| The regular expression validator: escapes for one character, and digits.
-}

import Chars
import RegExp.Reader as Reader exposing (Eaten(..), Reader, andThen, char, current, oneOf)


{-| Eats an escape for one character after its backslash.
-}
characterEscape : Reader -> Eaten
characterEscape =
    oneOf
        [ controlEscape
        , controlLetterEscape
        , zero
        , hexEscape
        , \reader -> unicodeEscape reader.mode.unicode reader
        , legacyOctalEscape
        , identityEscape
        ]


controlEscape : Reader -> Eaten
controlEscape reader =
    case Char.fromCode (current reader) of
        't' ->
            Reader.value 0x09 reader

        'n' ->
            Reader.value 0x0A reader

        'v' ->
            Reader.value 0x0B reader

        'f' ->
            Reader.value 0x0C reader

        'r' ->
            Reader.value 0x0D reader

        _ ->
            NotThere


isLetter : Int -> Bool
isLetter code =
    (code >= 0x41 && code <= 0x5A) || (code >= 0x61 && code <= 0x7A)


controlLetterEscape : Reader -> Eaten
controlLetterEscape reader =
    char 'c' reader
        |> andThen
            (\after ->
                if isLetter (current after) then
                    Reader.value (modBy 0x20 (current after)) after

                else
                    NotThere
            )


zero : Reader -> Eaten
zero reader =
    if current reader == 0x30 && not (Chars.isDecimalDigit (Reader.lookahead reader)) then
        Reader.value 0 reader

    else
        NotThere


hexEscape : Reader -> Eaten
hexEscape reader =
    case char 'x' reader |> andThen (fixedHexDigits 2) of
        NotThere ->
            if reader.mode.unicode && char 'x' reader /= NotThere then
                Invalid "Invalid escape"

            else
                NotThere

        eaten ->
            eaten


{-| `unicode` may be set without the `u` flag, for a character of a group's name.
-}
unicodeEscape : Bool -> Reader -> Eaten
unicodeEscape unicode reader =
    case char 'u' reader of
        Ate after ->
            case fixedHexDigits 4 after of
                Ate digitsEnd ->
                    if unicode && digitsEnd.value >= 0xD800 && digitsEnd.value <= 0xDBFF then
                        Reader.optionally (trailSurrogate digitsEnd.value) digitsEnd

                    else
                        Ate digitsEnd

                _ ->
                    if unicode then
                        bracedCodePoint after |> Reader.require "Invalid unicode escape"

                    else
                        NotThere

        _ ->
            NotThere


trailSurrogate : Int -> Reader -> Eaten
trailSurrogate lead reader =
    Reader.pair '\\' 'u' reader
        |> andThen (fixedHexDigits 4)
        |> andThen
            (\after ->
                if after.value >= 0xDC00 && after.value <= 0xDFFF then
                    Ate { after | value = (lead - 0xD800) * 0x0400 + (after.value - 0xDC00) + 0x00010000 }

                else
                    NotThere
            )


bracedCodePoint : Reader -> Eaten
bracedCodePoint reader =
    char '{' reader
        |> andThen (digits 16)
        |> andThen (char '}')
        |> andThen
            (\after ->
                if after.value <= 0x0010FFFF then
                    Ate after

                else
                    NotThere
            )


{-| Up to three octal digits, up to `\377`.
-}
legacyOctalEscape : Reader -> Eaten
legacyOctalEscape reader =
    let
        another total after =
            octalDigit after |> andThen (\{ value } -> Reader.value (total * 8 + value) after)

        more first =
            another first.value first
                |> andThen
                    (if first.value <= 3 then
                        \second -> Reader.optionally (another second.value) second

                     else
                        Ate
                    )
    in
    if reader.mode.unicode then
        NotThere

    else
        octalDigit reader |> andThen (Reader.optionally more)


identityEscape : Reader -> Eaten
identityEscape reader =
    let
        code =
            current reader

        isAllowed =
            if reader.mode.unicode then
                isSyntaxCharacter code || code == 0x2F

            else
                code >= 0 && code /= 0x63 && (not reader.mode.named || code /= 0x6B)
    in
    if isAllowed then
        Reader.value code reader

    else
        NotThere


isSyntaxCharacter : Int -> Bool
isSyntaxCharacter =
    Reader.isOneOf "$()*+.?[\\]^{|}"



-- DIGITS


digits : Int -> Reader -> Eaten
digits radix reader =
    let
        step total pos =
            let
                digit =
                    Chars.digitValue (Reader.at False pos reader)
            in
            if digit < radix then
                step (total * radix + digit) (pos + 1)

            else if pos == reader.pos then
                NotThere

            else
                Ate { reader | pos = pos, value = total }
    in
    step 0 reader.pos


octalDigit : Reader -> Eaten
octalDigit reader =
    let
        digit =
            Chars.digitValue (current reader)
    in
    if digit < 8 then
        Reader.value digit reader

    else
        NotThere


fixedHexDigits : Int -> Reader -> Eaten
fixedHexDigits length reader =
    let
        step remaining total pos =
            let
                digit =
                    Chars.digitValue (Reader.at False pos reader)
            in
            if remaining == 0 then
                Ate { reader | pos = pos, value = total }

            else if digit < 16 then
                step (remaining - 1) (total * 16 + digit) (pos + 1)

            else
                NotThere
    in
    step length 0 reader.pos
