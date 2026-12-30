module RegExp.Validator exposing (validate)

{-| The regular expression validator: flags, disjunctions, terms, quantifiers and groups.
-}

import Chars
import Dict
import RegExp.Classes as Classes
import RegExp.Escapes as Escapes
import RegExp.Reader as Reader exposing (Eaten(..), Mode, Reader, andThen, char, current, oneOf, optionally, require)
import Text


{-| The message of the error in a literal, if there is one.
-}
validate : Int -> String -> String -> Result String ()
validate ecmaVersion pattern flags =
    let
        sets =
            ecmaVersion >= 15 && String.contains "v" flags

        hasU =
            String.contains "u" flags

        mode =
            { source = pattern
            , ecmaVersion = ecmaVersion
            , unicode = sets || (hasU && ecmaVersion >= 6)
            , sets = sets
            , named = sets || (hasU && ecmaVersion >= 9)
            }
    in
    validateFlags ecmaVersion flags
        |> Result.andThen
            (\_ ->
                validatePattern mode |> Result.mapError (\message -> "Invalid regular expression: /" ++ pattern ++ "/: " ++ message)
            )


validateFlags : Int -> String -> Result String ()
validateFlags ecmaVersion flags =
    let
        validFlags =
            [ ( 0, "gim" ), ( 6, "uy" ), ( 9, "s" ), ( 13, "d" ), ( 15, "v" ) ]
                |> List.filter (\( added, _ ) -> added <= ecmaVersion)
                |> List.map Tuple.second
                |> String.concat

        check remaining =
            case String.uncons remaining of
                Just ( flag, others ) ->
                    if not (String.contains (String.fromChar flag) validFlags) then
                        Err "Invalid regular expression flag"

                    else if String.contains (String.fromChar flag) others then
                        Err "Duplicate regular expression flag"

                    else
                        check others

                Nothing ->
                    if ecmaVersion >= 15 && String.contains "u" flags && String.contains "v" flags then
                        Err "Invalid regular expression flag"

                    else
                        Ok ()
    in
    check flags


validatePattern : Mode -> Result String ()
validatePattern mode =
    case disjunction (Reader.start mode) of
        Ate reader ->
            if current reader == 0x29 then
                Err "Unmatched ')'"

            else if current reader == 0x5D || current reader == 0x7D then
                Err "Lone quantifier brackets"

            else if reader.maxBackReference > reader.groups then
                Err "Invalid escape"

            else if List.any (\name -> not (Dict.member name reader.groupNames)) reader.backReferences then
                Err "Invalid named capture referenced"

            else if not mode.named && mode.ecmaVersion >= 9 && not (Dict.isEmpty reader.groupNames) then
                -- A named group turns `\k` into a reference everywhere in the pattern.
                validatePattern { mode | named = True }

            else
                Ok ()

        NotThere ->
            Ok ()

        Invalid message ->
            Err message



-- DISJUNCTIONS AND TERMS


disjunction : Reader -> Eaten
disjunction reader =
    alternative reader.branch reader
        |> andThen (Reader.many (char '|' >> andThen (alternative reader.branch)))
        |> andThen
            (\after ->
                if quantifier True after /= NotThere then
                    Invalid "Nothing to repeat"

                else if current after == 0x7B then
                    Invalid "Lone quantifier brackets"

                else
                    Ate { after | branch = reader.branch }
            )


alternative : List Int -> Reader -> Eaten
alternative parent reader =
    Reader.many term
        (if reader.mode.ecmaVersion >= 16 then
            { reader | branch = reader.branches :: parent, branches = reader.branches + 1 }

         else
            reader
        )


term : Reader -> Eaten
term reader =
    case assertion reader of
        Ate after ->
            if after.quantifiable then
                case quantifier False after of
                    NotThere ->
                        Ate after

                    eaten ->
                        if reader.mode.unicode then
                            andThen (\_ -> Invalid "Invalid quantifier") eaten

                        else
                            eaten

            else
                Ate after

        NotThere ->
            (if reader.mode.unicode then
                atom reader

             else
                extendedAtom reader
            )
                |> andThen (optionally (quantifier False))

        Invalid message ->
            Invalid message


assertion : Reader -> Eaten
assertion =
    let
        quantifiable value reader =
            Ate { reader | quantifiable = value }

        lookaround eaten =
            eaten
                |> andThen (oneOf [ char '=', char '!' ])
                |> andThen disjunction
                |> andThen (char ')' >> require "Unterminated group")
    in
    oneOf
        [ oneOf [ char '^', char '$', Reader.pair '\\' 'B', Reader.pair '\\' 'b' ] >> andThen (quantifiable False)
        , Reader.pair '(' '?' >> lookaround >> andThen (quantifiable True)
        , \reader ->
            if reader.mode.ecmaVersion >= 9 then
                Reader.pair '(' '?' reader |> andThen (char '<') |> lookaround |> andThen (quantifiable False)

            else
                NotThere
        ]


{-| `noError` tells that the caller makes its own error.
-}
quantifier : Bool -> Reader -> Eaten
quantifier noError reader =
    oneOf [ char '*', char '+', char '?', bracedQuantifier noError ] reader
        |> andThen (optionally (char '?'))


bracedQuantifier : Bool -> Reader -> Eaten
bracedQuantifier noError reader =
    let
        maximum minimum after =
            Escapes.digits 10 after
                |> andThen
                    (\{ pos, value } ->
                        if value < minimum && not noError && Text.isAt pos "}" reader.mode.source then
                            Invalid "numbers out of order in {} quantifier"

                        else
                            Ate { after | pos = pos }
                    )

        bounds =
            char '{' reader
                |> andThen (Escapes.digits 10)
                |> andThen (\minimum -> optionally (char ',' >> andThen (optionally (maximum minimum.value))) minimum)
                |> andThen (char '}')
    in
    if bounds == NotThere && reader.mode.unicode && not noError && current reader == 0x7B then
        Invalid "Incomplete quantifier"

    else
        bounds



-- ATOMS


atom : Reader -> Eaten
atom =
    oneOf [ patternCharacter >> andThen (Reader.many patternCharacter), char '.', atomEscape, Classes.characterClass, uncapturingGroup, capturingGroup ]


extendedAtom : Reader -> Eaten
extendedAtom =
    oneOf
        [ char '.'
        , atomEscape
        , Classes.characterClass
        , uncapturingGroup
        , capturingGroup
        , invalidBracedQuantifier
        , extendedPatternCharacter
        ]


invalidBracedQuantifier : Reader -> Eaten
invalidBracedQuantifier reader =
    bracedQuantifier True reader |> andThen (\_ -> Invalid "Nothing to repeat")


patternCharacter : Reader -> Eaten
patternCharacter reader =
    if current reader == Text.endOfText || Escapes.isSyntaxCharacter (current reader) then
        NotThere

    else
        Reader.value (current reader) reader


extendedPatternCharacter : Reader -> Eaten
extendedPatternCharacter reader =
    if current reader == Text.endOfText || Reader.isOneOf "$()*+.?[^|" (current reader) then
        NotThere

    else
        Reader.value (current reader) reader


atomEscape : Reader -> Eaten
atomEscape reader =
    char '\\' reader
        |> andThen
            (\after ->
                let
                    eaten =
                        oneOf [ backReference, Classes.characterClassEscape, Escapes.characterEscape, namedBackReference ] after
                in
                if reader.mode.unicode then
                    -- Make the same message as V8.
                    eaten
                        |> require
                            (if current after == 0x63 then
                                "Invalid unicode escape"

                             else
                                "Invalid escape"
                            )

                else
                    eaten
            )


backReference : Reader -> Eaten
backReference reader =
    if current reader == 0x30 then
        NotThere

    else
        Escapes.digits 10 reader
            |> andThen
                (\after ->
                    if reader.mode.unicode then
                        -- The groups are counted at the end of the pattern.
                        Ate { after | maxBackReference = max after.value reader.maxBackReference }

                    else if after.value <= reader.groups then
                        Ate after

                    else
                        NotThere
                )


namedBackReference : Reader -> Eaten
namedBackReference reader =
    if reader.mode.named then
        char 'k' reader
            |> andThen (groupName >> require "Invalid named reference")
            |> andThen (\after -> Ate { after | backReferences = after.name :: after.backReferences })

    else
        NotThere



-- GROUPS


uncapturingGroup : Reader -> Eaten
uncapturingGroup reader =
    Reader.pair '(' '?' reader
        |> andThen
            (if reader.mode.ecmaVersion >= 16 then
                modifiers

             else
                Ate
            )
        |> andThen (char ':')
        |> andThen disjunction
        |> andThen (char ')' >> require "Unterminated group")


modifiers : Reader -> Eaten
modifiers reader =
    let
        ( addedEnd, added ) =
            readModifiers reader.mode.source reader.pos

        ( removedEnd, removed ) =
            readModifiers reader.mode.source (addedEnd + 1)
    in
    if hasDuplicate added then
        Invalid "Duplicate regular expression modifiers"

    else if not (Text.isAt addedEnd "-" reader.mode.source) then
        Ate { reader | pos = addedEnd }

    else if added == "" && removed == "" && Text.isAt removedEnd ":" reader.mode.source then
        Invalid "Invalid regular expression modifiers"

    else if hasDuplicate (added ++ removed) then
        Invalid "Duplicate regular expression modifiers"

    else
        Ate { reader | pos = removedEnd }


readModifiers : String -> Int -> ( Int, String )
readModifiers source start =
    let
        end pos =
            if Reader.isOneOf "ims" (Text.charAt pos source) then
                end (pos + 1)

            else
                pos
    in
    ( end start, String.slice start (end start) source )


hasDuplicate : String -> Bool
hasDuplicate text =
    case String.uncons text of
        Just ( modifier, others ) ->
            String.contains (String.fromChar modifier) others || hasDuplicate others

        Nothing ->
            False


capturingGroup : Reader -> Eaten
capturingGroup reader =
    char '(' reader
        |> andThen
            (\after ->
                if reader.mode.ecmaVersion >= 9 then
                    optionally (char '?' >> andThen (groupName >> require "Invalid group") >> andThen declareGroup) after

                else if current after == 0x3F then
                    Invalid "Invalid group"

                else
                    Ate after
            )
        |> andThen disjunction
        |> andThen (char ')' >> require "Unterminated group")
        |> andThen (\after -> Ate { after | groups = after.groups + 1 })


declareGroup : Reader -> Eaten
declareGroup ({ name, branch, groupNames } as reader) =
    let
        known =
            Maybe.withDefault [] (Dict.get name groupNames)
    in
    -- Before ES2025 there are no branches, and a name may not be used twice.
    if List.all (isSeparatedFrom branch) known then
        Ate { reader | groupNames = Dict.insert name (branch :: known) groupNames }

    else
        Invalid "Duplicate capture group name"


{-| Whether the branches are different alternatives of one disjunction, or inside such.
-}
isSeparatedFrom : List Int -> List Int -> Bool
isSeparatedFrom branch other =
    case List.filter (\ancestor -> List.member ancestor other) branch of
        nearest :: _ ->
            List.head branch /= Just nearest && List.head other /= Just nearest

        [] ->
            branch /= []


{-| Eats `<name>` into `name`.
-}
groupName : Reader -> Eaten
groupName reader =
    char '<' reader
        |> andThen (identifierName >> andThen (char '>') >> require "Invalid capture group name")


identifierName : Reader -> Eaten
identifierName reader =
    let
        append text after =
            { after | name = text ++ Text.fromCode after.value }

        parts after =
            case identifierCharacter (Chars.isIdentifierChar True) after of
                Ate more ->
                    parts (append after.name more)

                NotThere ->
                    Ate after

                Invalid message ->
                    Invalid message
    in
    identifierCharacter (Chars.isIdentifierStart True) reader |> andThen (append "" >> parts)


{-| Names take whole characters even without the `u` flag, since ES2020.
-}
identifierCharacter : (Int -> Bool) -> Reader -> Eaten
identifierCharacter isAllowed reader =
    let
        unicode =
            reader.mode.unicode || reader.mode.ecmaVersion >= 11

        code =
            Reader.at unicode reader.pos reader

        character =
            Ate { reader | pos = reader.pos + Text.width code, value = code }

        read =
            if code == 0x5C then
                case character |> andThen (Escapes.unicodeEscape unicode) of
                    NotThere ->
                        character

                    eaten ->
                        eaten

            else
                character
    in
    read
        |> andThen
            (\after ->
                if isAllowed after.value then
                    Ate after

                else
                    NotThere
            )
