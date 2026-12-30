module RegExp.Classes exposing (characterClass, characterClassEscape)

{-| The regular expression validator: character classes, their set notation and class escapes.
-}

import Chars
import RegExp.Escapes as Escapes
import RegExp.Properties as Properties
import RegExp.Reader as Reader exposing (Eaten(..), Reader, andThen, char, current, isOneOf, oneOf, optionally, require)
import Text


{-| The value of an atom that stands for more than one character.
-}
setValue : Int
setValue =
    -1


withStrings : Bool -> Reader -> Eaten
withStrings strings reader =
    Ate { reader | strings = strings }



-- CLASS ESCAPES


{-| Eats `d`, `p{..}` and the like after a backslash.
-}
characterClassEscape : Reader -> Eaten
characterClassEscape reader =
    let
        code =
            current reader
    in
    if isOneOf "dDsSwW" code then
        Reader.value setValue reader |> andThen (withStrings False)

    else if reader.mode.unicode && reader.mode.ecmaVersion >= 9 && isOneOf "pP" code then
        Reader.value setValue reader
            |> andThen (char '{')
            |> andThen propertyValueExpression
            |> andThen (char '}')
            |> require "Invalid property name"
            |> andThen
                (\after ->
                    if after.strings && code == 0x50 then
                        Invalid "Invalid property name"

                    else
                        Ate after
                )

    else
        NotThere


{-| Eats `name=value`, or a lone name or general category.
-}
propertyValueExpression : Reader -> Eaten
propertyValueExpression =
    oneOf [ propertyWithValue, loneProperty ]


propertyWithValue : Reader -> Eaten
propertyWithValue reader =
    let
        isNamePart code =
            Escapes.isLetter code || code == 0x5F
    in
    propertyName isNamePart reader
        |> andThen
            (\property ->
                char '=' property
                    |> andThen (propertyName isValuePart)
                    |> andThen
                        (\value ->
                            case Properties.valueOf reader.mode.ecmaVersion property.name value.name of
                                Properties.KnownValue ->
                                    withStrings False value

                                Properties.UnknownValue ->
                                    Invalid "Invalid property value"

                                Properties.UnknownProperty ->
                                    Invalid "Invalid property name"
                        )
            )


loneProperty : Reader -> Eaten
loneProperty reader =
    let
        { ecmaVersion, sets } =
            reader.mode
    in
    propertyName isValuePart reader
        |> andThen
            (\property ->
                if Properties.isBinary ecmaVersion property.name then
                    withStrings False property

                else if sets && Properties.isOfStrings ecmaVersion property.name then
                    withStrings True property

                else
                    Invalid "Invalid property name"
            )


isValuePart : Int -> Bool
isValuePart code =
    Escapes.isLetter code || Chars.isDecimalDigit code || code == 0x5F


{-| Eats at least one character into `name`.
-}
propertyName : (Int -> Bool) -> Reader -> Eaten
propertyName isPart reader =
    let
        end =
            nameEnd isPart reader.mode.source reader.pos
    in
    if end == reader.pos then
        NotThere

    else
        Ate { reader | pos = end, name = String.slice reader.pos end reader.mode.source }


nameEnd : (Int -> Bool) -> String -> Int -> Int
nameEnd isPart source pos =
    if isPart (Text.charAt pos source) then
        nameEnd isPart source (pos + 1)

    else
        pos



-- CLASSES


characterClass : Reader -> Eaten
characterClass reader =
    char '[' reader
        |> andThen classContents
        |> andThen (char ']' >> require "Unterminated character class")


{-| Eats what is between the brackets.
-}
classContents : Reader -> Eaten
classContents reader =
    let
        contents =
            optionally (char '^') reader |> andThen classRanges

        negated =
            char '^' reader /= NotThere
    in
    case contents of
        Ate after ->
            if negated && after.strings && current after == 0x5D then
                Invalid "Negated character class may contain strings"

            else
                contents

        _ ->
            contents


classRanges : Reader -> Eaten
classRanges reader =
    if current reader == 0x5D then
        withStrings False reader

    else if reader.mode.sets then
        classSetExpression reader

    else
        Reader.many classRange reader |> andThen (withStrings False)


classRange : Reader -> Eaten
classRange reader =
    classAtom reader
        |> andThen
            (\left ->
                case char '-' left |> andThen classAtom of
                    Ate right ->
                        if left.value == setValue || right.value == setValue then
                            if reader.mode.unicode then
                                Invalid "Invalid character class"

                            else
                                Ate right

                        else if left.value > right.value then
                            Invalid "Range out of order in character class"

                        else
                            Ate right

                    NotThere ->
                        -- The dash may still be there: it is the next atom then.
                        Ate left

                    Invalid message ->
                        Invalid message
            )


classAtom : Reader -> Eaten
classAtom reader =
    let
        code =
            current reader

        escape after =
            if reader.mode.unicode then
                -- Make the same message as V8.
                classEscape after
                    |> require
                        (if isOneOf "c01234567" (current after) then
                            "Invalid class escape"

                         else
                            "Invalid escape"
                        )

            else
                classEscape after
    in
    case char '\\' reader |> andThen escape of
        NotThere ->
            if code == Text.endOfText || code == 0x5D then
                NotThere

            else
                Reader.value code reader

        eaten ->
            eaten


classEscape : Reader -> Eaten
classEscape reader =
    if current reader == 0x62 then
        Reader.value 0x08 reader

    else if reader.mode.unicode && current reader == 0x2D then
        Reader.value 0x2D reader

    else
        oneOf [ classControlEscape, characterClassEscape, Escapes.characterEscape ] reader


{-| `\c` takes digits and the underscore only in a class.
-}
classControlEscape : Reader -> Eaten
classControlEscape reader =
    if reader.mode.unicode then
        NotThere

    else
        char 'c' reader
            |> andThen
                (\after ->
                    if Chars.isDecimalDigit (current after) || current after == 0x5F then
                        Reader.value (modBy 0x20 (current after)) after

                    else
                        NotThere
                )



-- SET NOTATION, with the `v` flag


invalidCharacter : String
invalidCharacter =
    "Invalid character in character class"


classSetExpression : Reader -> Eaten
classSetExpression reader =
    case classSetRange reader of
        Ate after ->
            classUnion False after

        NotThere ->
            classSetOperand reader
                |> require invalidCharacter
                |> andThen
                    (\first ->
                        oneOf
                            [ intersection >> andThen (Reader.many intersection)
                            , subtraction >> andThen (Reader.many subtraction)
                            , classUnion first.strings
                            ]
                            first
                    )

        Invalid message ->
            Invalid message


{-| Eats `&&operand`. The result has strings only if both sides have.
-}
intersection : Reader -> Eaten
intersection reader =
    Reader.pair '&' '&' reader
        |> andThen
            (\after ->
                if current after == 0x26 then
                    Invalid invalidCharacter

                else
                    classSetOperand after |> require invalidCharacter
            )
        |> andThen (\operand -> withStrings (reader.strings && operand.strings) operand)


{-| Eats `--operand`.
-}
subtraction : Reader -> Eaten
subtraction reader =
    Reader.pair '-' '-' reader
        |> andThen (classSetOperand >> require invalidCharacter)
        |> andThen (withStrings reader.strings)


classUnion : Bool -> Reader -> Eaten
classUnion strings reader =
    case classSetRange reader of
        Ate after ->
            classUnion strings after

        NotThere ->
            case classSetOperand reader of
                Ate after ->
                    classUnion (strings || after.strings) after

                NotThere ->
                    withStrings strings reader

                Invalid message ->
                    Invalid message

        Invalid message ->
            Invalid message


classSetRange : Reader -> Eaten
classSetRange reader =
    classSetCharacter reader
        |> andThen
            (\left ->
                char '-' left
                    |> andThen classSetCharacter
                    |> andThen
                        (\right ->
                            if left.value > right.value then
                                Invalid "Range out of order in character class"

                            else
                                Ate right
                        )
            )


classSetOperand : Reader -> Eaten
classSetOperand =
    oneOf
        [ classSetCharacter >> andThen (withStrings False)
        , classStringDisjunction
        , char '[' >> andThen classContents >> andThen (char ']')
        , char '\\' >> andThen characterClassEscape
        ]


{-| Eats `\q{abc|d}`.
-}
classStringDisjunction : Reader -> Eaten
classStringDisjunction reader =
    Reader.pair '\\' 'q' reader
        |> andThen (char '{' >> require "Invalid escape")
        |> andThen classString
        |> andThen (Reader.many alternativeString)
        |> andThen (char '}')


alternativeString : Reader -> Eaten
alternativeString reader =
    char '|' reader
        |> andThen classString
        |> andThen (\after -> withStrings (reader.strings || after.strings) after)


classString : Reader -> Eaten
classString =
    classStringFrom 0


classStringFrom : Int -> Reader -> Eaten
classStringFrom count reader =
    case classSetCharacter reader of
        Ate after ->
            classStringFrom (count + 1) after

        NotThere ->
            withStrings (count /= 1) reader

        Invalid message ->
            Invalid message


classSetCharacter : Reader -> Eaten
classSetCharacter reader =
    let
        code =
            current reader
    in
    if code == 0x5C then
        char '\\' reader |> andThen (oneOf [ Escapes.characterEscape, classSetEscape ])

    else if code == Text.endOfText || (code == Reader.lookahead reader && isOneOf "!#$%&*+,.:;<=>?@^`~" code) then
        NotThere

    else if isOneOf "()-/[]{|}" code then
        NotThere

    else
        Reader.value code reader


classSetEscape : Reader -> Eaten
classSetEscape reader =
    let
        code =
            current reader
    in
    if isOneOf "!#%&,-:;<=>@`~" code then
        Reader.value code reader

    else if code == 0x62 then
        Reader.value 0x08 reader

    else
        NotThere
