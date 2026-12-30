module Lookahead exposing (isAsyncFunction, isImportExpression, isLet, isOf, strictDirective, usingKind)

{-| Looking at the text behind the current token, to tell apart what starts with the same word.
-}

import Chars
import Eat
import State exposing (Config, State)
import Text
import Token exposing (Token(..))


skipSpaceFrom : Int -> Config -> Int
skipSpaceFrom index { inModule, source } =
    Chars.spaceEnd inModule index source


isWordPart : Int -> Bool
isWordPart code =
    Chars.isIdentifierChar True code || code == 0x5C


{-| The end of the identifier-like word that has begun before the index.
-}
wordEnd : Int -> String -> Int
wordEnd index source =
    let
        code =
            Text.charAt index source
    in
    if Chars.isIdentifierChar True code then
        wordEnd (index + Text.width code) source

    else
        index


{-| The word at the index, with a backslash if it goes on with an escape.
-}
wordAt : Int -> String -> String
wordAt start source =
    let
        end =
            wordEnd (start + Text.width (Text.charAt start source)) source
    in
    if Text.isAt end "\\" source then
        String.slice start (end + 1) source

    else
        String.slice start end source


isOperator : String -> Bool
isOperator word =
    word == "in" || word == "instanceof"


{-| Whether `let` starts a declaration. `isBody` is set in single-statement positions, where only `let [`
is certainly not an identifier.
-}
isLet : Bool -> State -> Bool
isLet isBody state =
    if not (Eat.isContextual "let" state) || state.config.ecmaVersion < 6 then
        False

    else
        let
            next =
                skipSpaceFrom state.cursor.pos state.config

            code =
                Text.charAt next state.config.source
        in
        (code == 0x5B || code == 0x5C)
            || (not isBody
                    && (code == 0x7B || (Chars.isIdentifierStart True code && not (isOperator (wordAt next state.config.source))))
               )


{-| Whether `async` is followed by `function` on the same line.
-}
isAsyncFunction : State -> Bool
isAsyncFunction ({ config, cursor } as state) =
    if not (Eat.isContextual "async" state) || config.ecmaVersion < 8 then
        False

    else
        let
            next =
                skipSpaceFrom cursor.pos config
        in
        Text.startsWithAt next "function" config.source
            && not (Chars.hasLineBreak cursor.pos next config.source)
            && not (isWordPart (Text.charAt (next + 8) config.source))


{-| The kind of the `using` or `await using` declaration that starts here, if one does.
-}
usingKind : Bool -> State -> Maybe String
usingKind isFor ({ config, cursor } as state) =
    if config.ecmaVersion < 17 then
        Nothing

    else if Eat.isContextual "using" state then
        if isUsingName isFor cursor.pos config then
            Just "using"

        else
            Nothing

    else if Eat.isContextual "await" state then
        let
            start =
                skipSpaceFrom cursor.pos config

            end =
                start + 5
        in
        if
            Text.startsWithAt start "using" config.source
                && not (Chars.hasLineBreak cursor.pos start config.source)
                && (end < config.length)
                && not (isWordPart (Text.charAt end config.source))
                && isUsingName False end config
        then
            Just "await using"

        else
            Nothing

    else
        Nothing


{-| Whether a name to declare follows `using` on the same line.
-}
isUsingName : Bool -> Int -> Config -> Bool
isUsingName isFor usingEnd config =
    let
        start =
            skipSpaceFrom usingEnd config

        code =
            Text.charAt start config.source

        word =
            wordAt start config.source

        afterOf =
            skipSpaceFrom (start + 2) config
    in
    if Chars.hasLineBreak usingEnd start config.source || not (Chars.isIdentifierStart True code || code == 0x5C) then
        False

    else if isFor && word == "of" then
        Text.isAt afterOf "=" config.source
            && not (Text.isAt (afterOf + 1) "=" config.source)
            && not (Text.isAt (afterOf + 1) ">" config.source)

    else
        not (isOperator word)


{-| Whether `import` is followed by a parenthesis or a dot, and starts no declaration.
-}
isImportExpression : State -> Bool
isImportExpression { config, cursor, token } =
    let
        next =
            skipSpaceFrom cursor.pos config
    in
    (config.ecmaVersion > 10 && token.type_ == KwImport)
        && (Text.isAt next "(" config.source || Text.isAt next "." config.source)


isOf : State -> Bool
isOf state =
    state.config.ecmaVersion >= 6 && Eat.isContextual "of" state



-- DIRECTIVES


{-| Whether a `"use strict"` directive is in the prologue at the index.
-}
strictDirective : Int -> Config -> Bool
strictDirective index config =
    let
        start =
            skipSpaceFrom index config
    in
    case ( config.ecmaVersion >= 5, Chars.stringLiteralEnd start config.source ) of
        ( True, Just end ) ->
            if String.slice (start + 1) (end - 1) config.source == "use strict" then
                endsDirective end config

            else
                let
                    next =
                        skipSpaceFrom end config
                in
                if Text.isAt next ";" config.source then
                    strictDirective (next + 1) config

                else
                    strictDirective next config

        _ ->
            False


{-| Whether the text after a directive's string cannot continue the expression.
-}
endsDirective : Int -> Config -> Bool
endsDirective stringEnd config =
    let
        next =
            skipSpaceFrom stringEnd config

        char =
            String.slice next (next + 1) config.source
    in
    if char == "" || char == ";" || char == "}" then
        True

    else if String.contains char "(`.[/*%<>=,?^&" || not (Chars.hasLineBreak stringEnd next config.source) then
        False

    else if char == "+" || char == "-" then
        Text.isAt (next + 1) char config.source

    else if char == "!" then
        not (Text.isAt (next + 1) "=" config.source)

    else
        char /= "i" || not (isOperator (wordAt next config.source))
