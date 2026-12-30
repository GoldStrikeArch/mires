module Literals exposing (TokenRead, Word, readNumber, readRegExp, readString, readTemplate, readWord)

{-| The tokenizer's words and its number, string, template and regular expression literals.
-}

import Ast exposing (Literal(..), RegExp)
import Chars
import Digits exposing (Digits(..))
import RegExp.Validator
import State exposing (Config, Cursor, Failure)
import Text
import Token exposing (Token)


type alias TokenRead =
    { type_ : Token, value : String, literal : Literal, end : Cursor }


advance : Int -> Cursor -> Cursor
advance count { pos, line, lineStart } =
    Cursor (pos + count) line lineStart


startLine : Int -> Cursor -> Cursor
startLine pos { line } =
    Cursor pos (line + 1) pos


moveTo : Int -> Cursor -> Cursor
moveTo pos { line, lineStart } =
    Cursor pos line lineStart



-- NUMBERS


readNumber : Config -> Bool -> Cursor -> Result Failure TokenRead
readNumber config strict start =
    let
        done ( pos, literal ) =
            { type_ = Token.Num, value = "", literal = literal, end = moveTo pos start }

        radixNumber =
            case String.toLower (String.slice start.pos (start.pos + 2) config.source) of
                "0x" ->
                    Just 16

                "0o" ->
                    since2015 8

                "0b" ->
                    since2015 2

                _ ->
                    Nothing

        since2015 radix =
            if config.ecmaVersion >= 6 then
                Just radix

            else
                Nothing
    in
    Result.map done <|
        case radixNumber of
            Just radix ->
                readRadixNumber config radix start.pos

            Nothing ->
                if Text.isAt start.pos "." config.source then
                    readFraction config start.pos start.pos

                else
                    readDecimalNumber config strict start.pos


readRadixNumber : Config -> Int -> Int -> Result Failure ( Int, Literal )
readRadixNumber config radix start =
    Digits.readInt config radix AsManyAsThereAre (start + 2)
        |> Result.andThen
            (\{ pos, value } ->
                case value of
                    Nothing ->
                        Err (Failure pos (start + 2) ("Expected number in radix " ++ String.fromInt radix))

                    Just number ->
                        if config.ecmaVersion >= 11 && Text.isAt pos "n" config.source then
                            Ok ( pos + 1, BigIntLiteral (Digits.toDecimal radix (digitsBetween (start + 2) pos config)) )

                        else
                            checkNumberEnd config pos (NumberLiteral number)
            )


digitsBetween : Int -> Int -> Config -> String
digitsBetween start end config =
    String.replace "_" "" (String.slice start end config.source)


checkNumberEnd : Config -> Int -> Literal -> Result Failure ( Int, Literal )
checkNumberEnd config pos literal =
    if Chars.isIdentifierStart True (Text.charAt pos config.source) then
        Err (Failure pos pos "Identifier directly after number")

    else
        Ok ( pos, literal )


readDecimalNumber : Config -> Bool -> Int -> Result Failure ( Int, Literal )
readDecimalNumber config strict start =
    Digits.readInt config 10 MaybeLegacyOctal start
        |> Result.andThen
            (\{ pos } ->
                let
                    digits =
                        digitsBetween start pos config

                    isOctal =
                        pos - start >= 2 && Text.isAt start "0" config.source
                in
                if isOctal && strict then
                    Err (Failure pos start "Invalid number")

                else if isOctal && not (String.any (\digit -> digit == '8' || digit == '9') digits) then
                    checkNumberEnd config pos (toNumber (Digits.toDecimal 8 digits))

                else if not isOctal && config.ecmaVersion >= 11 && Text.isAt pos "n" config.source then
                    checkNumberEnd config (pos + 1) (BigIntLiteral digits)

                else
                    readFraction config start pos
            )


{-| Reads what may follow the digits before the point.
-}
readFraction : Config -> Int -> Int -> Result Failure ( Int, Literal )
readFraction config start end =
    let
        fractionEnd =
            if Text.isAt end "." config.source then
                Digits.readInt config 10 AsManyAsThereAre (end + 1) |> Result.map .pos

            else
                Ok end
    in
    fractionEnd
        |> Result.andThen (readExponent config start)
        |> Result.andThen (\pos -> checkNumberEnd config pos (toNumber (digitsBetween start pos config)))


readExponent : Config -> Int -> Int -> Result Failure Int
readExponent config start pos =
    if String.toLower (String.slice pos (pos + 1) config.source) == "e" then
        let
            sign =
                String.slice (pos + 1) (pos + 2) config.source

            digitsStart =
                if sign == "+" || sign == "-" then
                    pos + 2

                else
                    pos + 1
        in
        Digits.readInt config 10 AsManyAsThereAre digitsStart
            |> Result.andThen
                (\exponent ->
                    if exponent.value == Nothing then
                        Err (Failure exponent.pos start "Invalid number")

                    else
                        Ok exponent.pos
                )

    else
        Ok pos


toNumber : String -> Literal
toNumber digits =
    NumberLiteral (Maybe.withDefault 0 (String.toFloat digits))



-- ESCAPES


{-| A malformed escape inside a template is only an error if the template is untagged, unless it is
`fatal`.
-}
type alias EscapeFailure =
    { fatal : Bool, failure : Failure }


invalid : Int -> Int -> String -> Result EscapeFailure a
invalid raisedAt pos message =
    Err { fatal = False, failure = Failure raisedAt pos message }


readHexChar : Config -> Int -> Int -> Result EscapeFailure { pos : Int, code : Int }
readHexChar config length start =
    case Digits.readInt config 16 (Exactly length) start of
        Ok { pos, value } ->
            case value of
                Just code ->
                    Ok { pos = pos, code = round code }

                Nothing ->
                    invalid pos start "Bad character escape sequence"

        Err failure ->
            Err { fatal = True, failure = failure }


{-| Reads the digits of a `\u` escape, with or without braces.
-}
readCodePoint : Config -> Int -> Int -> Result EscapeFailure { pos : Int, code : Int }
readCodePoint config tokenStart start =
    if not (Text.isAt start "{" config.source) then
        readHexChar config 4 start

    else if config.ecmaVersion < 6 then
        Err { fatal = True, failure = Failure start tokenStart "Unexpected token" }

    else
        let
            digitsStart =
                start + 1

            length =
                Text.find "}" digitsStart config.source |> Maybe.map (\end -> end - digitsStart)
        in
        -- Without a closing brace there are no digits to read.
        readHexChar config (Maybe.withDefault -1 length) digitsStart
            |> Result.andThen
                (\{ pos, code } ->
                    if code > 0x0010FFFF then
                        invalid (pos + 1) digitsStart "Code point out of bounds"

                    else
                        Ok { pos = pos + 1, code = code }
                )


{-| Reads an escape from its backslash on, and gives what it stands for.
-}
readEscapedChar :
    Config
    -> { strict : Bool, inTemplate : Bool, tokenStart : Int }
    -> Cursor
    -> Result EscapeFailure ( String, Cursor )
readEscapedChar config { strict, inTemplate, tokenStart } cursor =
    let
        char =
            String.slice (cursor.pos + 1) (cursor.pos + 2) config.source

        after =
            advance 2 cursor

        character { pos, code } =
            ( Text.fromCode code, moveTo pos cursor )

        noOctal length =
            if inTemplate then
                invalid (after.pos + length) cursor.pos "Octal literal in template string"

            else
                invalid (after.pos + length) cursor.pos "Octal literal in strict mode"
    in
    case char of
        "n" ->
            Ok ( "\n", after )

        "r" ->
            Ok ( "\u{000D}", after )

        "x" ->
            readHexChar config 2 after.pos |> Result.map character

        "u" ->
            readCodePoint config tokenStart after.pos |> Result.map character

        "t" ->
            Ok ( "\t", after )

        "b" ->
            Ok ( "\u{0008}", after )

        "v" ->
            Ok ( "\u{000B}", after )

        "f" ->
            Ok ( "\u{000C}", after )

        "\u{000D}" ->
            if Text.isAt after.pos "\n" config.source then
                Ok ( "", startLine (after.pos + 1) cursor )

            else
                Ok ( "", startLine after.pos cursor )

        _ ->
            if char == "\n" || char == "\u{2028}" || char == "\u{2029}" then
                Ok ( "", startLine after.pos cursor )

            else if char == "8" || char == "9" then
                if strict then
                    invalid after.pos (cursor.pos + 1) "Invalid escape sequence"

                else if inTemplate then
                    invalid after.pos (cursor.pos + 1) "Invalid escape sequence in template string"

                else
                    Ok ( char, after )

            else if char >= "0" && char <= "7" then
                let
                    ( length, code ) =
                        readOctal config.source (cursor.pos + 1) 0 0

                    next =
                        String.slice (after.pos + length - 1) (after.pos + length) config.source

                    isNull =
                        length == 1 && code == 0 && next /= "8" && next /= "9"
                in
                if not isNull && (strict || inTemplate) then
                    noOctal (length - 1)

                else
                    Ok (character { pos = after.pos + length - 1, code = code })

            else
                Ok ( char, after )


{-| The length and value of up to three octal digits, up to `\377`.
-}
readOctal : String -> Int -> Int -> Int -> ( Int, Int )
readOctal source start length code =
    let
        digit =
            Chars.digitValue (Text.charAt (start + length) source)
    in
    if length == 3 || digit > 7 || code * 8 + digit > 255 then
        ( length, code )

    else
        readOctal source start (length + 1) (code * 8 + digit)



-- STRINGS


{-| The next character that needs a closer look: the given one, a backslash, a line break or the end.
-}
plainEnd : Int -> String -> Int -> Int
plainEnd stop source pos =
    let
        code =
            Text.charAt pos source
    in
    if code == stop || code == 0x5C || code == Text.endOfText || Chars.isNewLine code then
        pos

    else
        plainEnd stop source (pos + Text.width code)


readString : Config -> Bool -> Cursor -> Result Failure TokenRead
readString config strict start =
    let
        escapes =
            { strict = strict, inTemplate = False, tokenStart = start.pos }

        quote =
            Text.charAt start.pos config.source

        -- `chunks` holds what is read so far, the last piece first.
        read chunks chunkStart from =
            let
                cursor =
                    moveTo (plainEnd quote config.source from.pos) from

                code =
                    Text.charAt cursor.pos config.source
            in
            if code == quote then
                let
                    value =
                        String.concat (List.reverse (String.slice chunkStart cursor.pos config.source :: chunks))
                in
                Ok { type_ = Token.StringToken, value = value, literal = StringLiteral value, end = advance 1 cursor }

            else if code == 0x5C then
                case readEscapedChar config escapes cursor of
                    Ok ( char, after ) ->
                        read (char :: String.slice chunkStart cursor.pos config.source :: chunks) after.pos after

                    Err { failure } ->
                        Err failure

            else if config.ecmaVersion >= 10 && (code == 0x2028 || code == 0x2029) then
                read chunks chunkStart (startLine (cursor.pos + 1) cursor)

            else
                Err (Failure cursor.pos start.pos "Unterminated string constant")
    in
    read [] (start.pos + 1) (advance 1 start)



-- TEMPLATES


{-| Reads a template element, or the end of one if the last token was an element.
-}
readTemplate : Config -> Bool -> Bool -> Cursor -> Result Failure TokenRead
readTemplate config strict afterElement start =
    let
        escapes =
            { strict = strict, inTemplate = True, tokenStart = start.pos }

        read chunks chunkStart from =
            let
                cursor =
                    moveTo (elementPlainEnd config.source from.pos) from

                code =
                    Text.charAt cursor.pos config.source
            in
            if code == Text.endOfText then
                Err (Failure cursor.pos start.pos "Unterminated template")

            else if code == 0x60 || code == 0x24 then
                if cursor.pos == start.pos && afterElement then
                    Ok (elementEnd code cursor)

                else
                    Ok
                        { type_ = Token.Template
                        , value = String.concat (List.reverse (String.slice chunkStart cursor.pos config.source :: chunks))
                        , literal = NullLiteral
                        , end = cursor
                        }

            else if code == 0x5C then
                case readEscapedChar config escapes cursor of
                    Ok ( char, after ) ->
                        read (char :: String.slice chunkStart cursor.pos config.source :: chunks) after.pos after

                    Err { fatal, failure } ->
                        if fatal || config.ecmaVersion < 9 then
                            Err failure

                        else
                            readInvalidTemplate config start.pos (moveTo failure.raisedAt cursor)

            else
                let
                    after =
                        startLine (lineBreakEnd config.source code cursor.pos) cursor

                    lineBreak =
                        if code == 0x0D then
                            "\n"

                        else
                            Text.fromCode code
                in
                read (lineBreak :: String.slice chunkStart cursor.pos config.source :: chunks) after.pos after
    in
    read [] start.pos start


{-| The backquote or `${` after an element.
-}
elementEnd : Int -> Cursor -> TokenRead
elementEnd code cursor =
    if code == 0x60 then
        { type_ = Token.BackQuote, value = "", literal = NullLiteral, end = advance 1 cursor }

    else
        { type_ = Token.DollarBraceL, value = "", literal = NullLiteral, end = advance 2 cursor }


{-| Skips to the end of an element with a malformed escape.
-}
readInvalidTemplate : Config -> Int -> Cursor -> Result Failure TokenRead
readInvalidTemplate config start from =
    let
        cursor =
            moveTo (elementPlainEnd config.source from.pos) from

        code =
            Text.charAt cursor.pos config.source
    in
    if code == Text.endOfText then
        Err (Failure cursor.pos start "Unterminated template")

    else if code == 0x60 || code == 0x24 then
        Ok
            { type_ = Token.InvalidTemplate
            , value = String.slice start cursor.pos config.source
            , literal = NullLiteral
            , end = cursor
            }

    else if code == 0x5C then
        -- An escaped line break is not counted.
        readInvalidTemplate config start (advance (1 + Text.width (Text.charAt (cursor.pos + 1) config.source)) cursor)

    else
        readInvalidTemplate config start (startLine (lineBreakEnd config.source code cursor.pos) cursor)


{-| Like `plainEnd`, stopping at a backquote or `${`.
-}
elementPlainEnd : String -> Int -> Int
elementPlainEnd source pos =
    let
        code =
            Text.charAt pos source
    in
    if
        (code == 0x60 || code == 0x5C || code == Text.endOfText || Chars.isNewLine code)
            || (code == 0x24 && Text.isAt (pos + 1) "{" source)
    then
        pos

    else
        elementPlainEnd source (pos + Text.width code)


lineBreakEnd : String -> Int -> Int -> Int
lineBreakEnd source code pos =
    if code == 0x0D && Text.isAt (pos + 1) "\n" source then
        pos + 2

    else
        pos + 1



-- WORDS


type alias Word =
    { text : String, containsEsc : Bool, end : Int }


{-| Reads an identifier or the flags of a regular expression, with its escapes resolved.
-}
readWord : Config -> Int -> Int -> Result Failure Word
readWord config tokenStart start =
    let
        astral =
            config.ecmaVersion >= 6

        end =
            wordEnd astral config.source start
    in
    if Text.isAt end "\\" config.source then
        readEscapedWord config tokenStart astral [ String.slice start end config.source ] (end == start) end

    else
        Ok { text = String.slice start end config.source, containsEsc = False, end = end }


wordEnd : Bool -> String -> Int -> Int
wordEnd astral source index =
    let
        code =
            Text.charAt index source
    in
    if Chars.isIdentifierChar astral code then
        wordEnd astral source (index + Text.width code)

    else
        index


{-| Goes on from a backslash in a word.
-}
readEscapedWord : Config -> Int -> Bool -> List String -> Bool -> Int -> Result Failure Word
readEscapedWord config tokenStart astral chunks isFirst backslash =
    if not (Text.isAt (backslash + 1) "u" config.source) then
        Err (Failure (backslash + 1) (backslash + 1) "Expecting Unicode escape sequence \\uXXXX")

    else
        case readCodePoint config tokenStart (backslash + 2) of
            Err { failure } ->
                Err failure

            Ok { pos, code } ->
                let
                    isValid =
                        if isFirst then
                            Chars.isIdentifierStart astral code

                        else
                            Chars.isIdentifierChar astral code

                    end =
                        wordEnd astral config.source pos

                    read =
                        String.slice pos end config.source :: Text.fromCode code :: chunks
                in
                if not isValid then
                    Err (Failure pos backslash "Invalid Unicode escape")

                else if Text.isAt end "\\" config.source then
                    readEscapedWord config tokenStart astral read False end

                else
                    Ok { text = String.concat (List.reverse read), containsEsc = True, end = end }



-- REGULAR EXPRESSIONS


{-| Reads a regular expression literal from its slash on. `index` is how many came before it.
-}
readRegExp : Config -> Int -> Cursor -> Result Failure { regExp : RegExp, end : Cursor }
readRegExp config index slash =
    let
        start =
            slash.pos + 1
    in
    case patternEnd config.source { escaped = False, inClass = False } start of
        Err pos ->
            Err (Failure pos start "Unterminated regular expression")

        Ok end ->
            readWord config slash.pos (end + 1)
                |> Result.andThen
                    (\flags ->
                        let
                            pattern =
                                String.slice start end config.source
                        in
                        if flags.containsEsc then
                            Err (Failure flags.end (end + 1) "Unexpected token")

                        else
                            case RegExp.Validator.validate config.ecmaVersion pattern flags.text of
                                Err message ->
                                    Err (Failure flags.end start message)

                                Ok () ->
                                    Ok
                                        { regExp = { pattern = pattern, flags = flags.text, index = index }
                                        , end = moveTo flags.end slash
                                        }
                    )


{-| The offset of the slash that ends the pattern, or where the line or the text ends before it.
-}
patternEnd : String -> { escaped : Bool, inClass : Bool } -> Int -> Result Int Int
patternEnd source { escaped, inClass } pos =
    let
        code =
            Text.charAt pos source
    in
    if code == Text.endOfText || Chars.isNewLine code then
        Err pos

    else if escaped then
        patternEnd source { escaped = False, inClass = inClass } (pos + Text.width code)

    else if code == 0x2F && not inClass then
        Ok pos

    else
        patternEnd source
            { escaped = code == 0x5C, inClass = code == 0x5B || (inClass && code /= 0x5D) }
            (pos + Text.width code)
