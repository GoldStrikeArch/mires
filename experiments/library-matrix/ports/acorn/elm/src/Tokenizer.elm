module Tokenizer exposing (initialSpace, next, nextAfterName, nextToken, rereadRegExp)

{-| The tokenizer: white space, comments, punctuation, and what moves to the next token.
-}

import Ast exposing (Literal(..))
import Chars
import Context exposing (Context(..))
import Literals exposing (TokenRead)
import Set
import State exposing (Comment, Config, Cursor, Failure, State, Step(..), TokenInfo, setParsing)
import Text
import Token exposing (Token(..))


{-| Moves to the next token. An escaped keyword is only valid as a name.
-}
next : State -> Step ()
next state =
    if state.token.containsEsc then
        case Token.word state.token.type_ of
            Just word ->
                State.raise state.token.start ("Escape sequence in keyword " ++ word) state

            Nothing ->
                nextAfterName state

    else
        nextAfterName state


{-| `next` where the current token is used as a name.
-}
nextAfterName : State -> Step ()
nextAfterName state =
    readNext state.token state


{-| Reads the first token.
-}
nextToken : State -> Step ()
nextToken state =
    readNext state.last state


{-| Reads a token behind the one that becomes the last.
-}
readNext : TokenInfo -> State -> Step ()
readNext last state =
    case state.context of
        TemplateContext :: _ ->
            readTemplateToken (startToken last state.cursor state.parsing.comments state)

        _ ->
            case skipSpace state.config state.parsing.comments state.cursor of
                Ok ( cursor, comments ) ->
                    readToken (startToken last cursor comments state)

                Err failure ->
                    State.fail state.config failure


{-| The state at the start of a token, with the one before still in place.
-}
startToken : TokenInfo -> Cursor -> List Comment -> State -> State
startToken last cursor comments state =
    { config = state.config
    , cursor = cursor
    , token = state.token
    , last = last
    , context = state.context
    , exprAllowed = state.exprAllowed
    , arrow = state.arrow
    , errors = state.errors
    , seen = state.seen
    , parsing =
        if state.config.comments then
            let
                parsing =
                    state.parsing
            in
            { parsing | comments = comments }

        else
            state.parsing
    }


finishToken : Token -> String -> Literal -> Bool -> Cursor -> State -> Step ()
finishToken type_ value literal containsEsc end state =
    let
        { config, cursor, last } =
            state

        ( context, exprAllowed ) =
            Context.update
                { previous = state.token.type_
                , token = type_
                , value = value
                , ecmaVersion = config.ecmaVersion
                , lineBreakBefore = \_ -> Chars.hasLineBreak last.end cursor.pos config.source
                }
                state.context
                state.exprAllowed
    in
    Good ()
        { config = config
        , cursor = end
        , token =
            { type_ = type_
            , value = value
            , literal = literal
            , containsEsc = containsEsc
            , start = cursor.pos
            , end = end.pos
            , startLoc = State.position config cursor
            , endLoc = State.position config end
            }
        , last = last
        , context = context
        , exprAllowed = exprAllowed
        , arrow = state.arrow
        , errors = state.errors
        , seen = state.seen
        , parsing = state.parsing
        }


finishRead : State -> Result Failure TokenRead -> Step ()
finishRead state result =
    case result of
        Ok { type_, value, literal, end } ->
            finishToken type_ value literal state.token.containsEsc end state

        Err failure ->
            State.fail state.config failure


advance : Int -> Cursor -> Cursor
advance count { pos, line, lineStart } =
    Cursor (pos + count) line lineStart



-- WHITE SPACE AND COMMENTS


{-| Skips the `#!` line that a script or module may start with.
-}
initialSpace : State -> State
initialSpace state =
    if state.config.ecmaVersion >= 14 && String.startsWith "#!" state.config.source then
        let
            ( cursor, comments ) =
                skipLineComment state.config 2 state.parsing.comments state.cursor
        in
        startToken state.last cursor comments state

    else
        state


skipSpace : Config -> List Comment -> Cursor -> Result Failure ( Cursor, List Comment )
skipSpace config comments cursor =
    let
        ( pos, line, lineStart ) =
            whiteSpaceEnd config.source cursor.pos cursor.line cursor.lineStart

        start =
            Cursor pos line lineStart
    in
    if not (Text.isAt pos "/" config.source) then
        Ok ( start, comments )

    else
        case String.slice (pos + 1) (pos + 2) config.source of
            "/" ->
                let
                    ( after, more ) =
                        skipLineComment config 2 comments start
                in
                skipSpace config more after

            "*" ->
                case Text.find "*/" (pos + 2) config.source of
                    Just textEnd ->
                        let
                            end =
                                blockCommentEnd config (textEnd + 2) start
                        in
                        skipSpace config (addComment config True 2 textEnd start end comments) end

                    Nothing ->
                        Err (Failure (pos + 2) pos "Unterminated comment")

            _ ->
                Ok ( start, comments )


whiteSpaceEnd : String -> Int -> Int -> Int -> ( Int, Int, Int )
whiteSpaceEnd source pos line lineStart =
    let
        code =
            Text.charAt pos source
    in
    if code == 0x20 then
        whiteSpaceEnd source (pos + 1) line lineStart

    else if code == 0x0D && Text.isAt (pos + 1) "\n" source then
        whiteSpaceEnd source (pos + 2) (line + 1) (pos + 2)

    else if Chars.isNewLine code then
        whiteSpaceEnd source (pos + 1) (line + 1) (pos + 1)

    else if Chars.isWhiteSpace code then
        whiteSpaceEnd source (pos + 1) line lineStart

    else
        ( pos, line, lineStart )


{-| The cursor behind a block comment. Its lines are only counted if the options ask for locations.
-}
blockCommentEnd : Config -> Int -> Cursor -> Cursor
blockCommentEnd config end cursor =
    if config.locations then
        countLines config.source end cursor.pos cursor.line cursor.lineStart

    else
        Cursor end cursor.line cursor.lineStart


countLines : String -> Int -> Int -> Int -> Int -> Cursor
countLines source end from line lineStart =
    case Chars.nextLineBreak from end source of
        Just after ->
            countLines source end after (line + 1) after

        Nothing ->
            Cursor end line lineStart


skipLineComment : Config -> Int -> List Comment -> Cursor -> ( Cursor, List Comment )
skipLineComment config startSkip comments start =
    let
        end =
            Cursor (Chars.lineEnd (start.pos + startSkip) config.source) start.line start.lineStart
    in
    ( end, addComment config False startSkip end.pos start end comments )


addComment : Config -> Bool -> Int -> Int -> Cursor -> Cursor -> List Comment -> List Comment
addComment config block startSkip textEnd start end comments =
    if config.comments then
        { block = block
        , start = start
        , end = end
        , text = String.slice (start.pos + startSkip) textEnd config.source
        }
            :: comments

    else
        comments


{-| Skips an HTML-like comment, and reads the token behind it.
-}
skipHtmlComment : Int -> State -> Step ()
skipHtmlComment startSkip state =
    let
        ( cursor, comments ) =
            skipLineComment state.config startSkip state.parsing.comments state.cursor
    in
    readNext state.last (startToken state.last cursor comments state)



-- TOKENS


readTemplateToken : State -> Step ()
readTemplateToken state =
    if state.cursor.pos >= state.config.length then
        finishToken Eof "" NullLiteral state.token.containsEsc state.cursor state

    else
        let
            afterElement =
                state.token.type_ == Template || state.token.type_ == InvalidTemplate
        in
        Literals.readTemplate state.config state.parsing.strict afterElement state.cursor
            |> finishRead state


readToken : State -> Step ()
readToken state =
    let
        code =
            Text.charAt state.cursor.pos state.config.source
    in
    if code == Text.endOfText then
        finishToken Eof "" NullLiteral state.token.containsEsc state.cursor state

    else if code == 0x5C || Chars.isIdentifierStart (state.config.ecmaVersion >= 6) code then
        readWord state

    else
        readTokenFromChar code state


readWord : State -> Step ()
readWord state =
    let
        { config, cursor } =
            state
    in
    case Literals.readWord config cursor.pos cursor.pos of
        Ok { text, containsEsc, end } ->
            let
                type_ =
                    if Set.member text config.words.keywords then
                        case Token.fromKeyword text of
                            Just keyword ->
                                -- Escaped, these two are read as names.
                                if containsEsc && (keyword == KwIn || keyword == KwInstanceof) then
                                    Name

                                else
                                    keyword

                            Nothing ->
                                Name

                    else
                        Name
            in
            finishToken type_ text NullLiteral containsEsc (Cursor end cursor.line cursor.lineStart) state

        Err failure ->
            State.fail config failure


finishOp : Token -> Int -> State -> Step ()
finishOp type_ size state =
    let
        { pos } =
            state.cursor
    in
    finishToken type_
        (String.slice pos (pos + size) state.config.source)
        NullLiteral
        state.token.containsEsc
        (advance size state.cursor)
        state


unexpectedCharacter : Int -> State -> Step a
unexpectedCharacter pos state =
    let
        end =
            pos + Text.width (Text.charAt pos state.config.source)
    in
    State.fail state.config
        (Failure pos pos ("Unexpected character '" ++ String.slice pos end state.config.source ++ "'"))


readTokenFromChar : Int -> State -> Step ()
readTokenFromChar code state =
    let
        { ecmaVersion, source } =
            state.config

        -- The character at a distance.
        peek distance =
            String.slice (state.cursor.pos + distance) (state.cursor.pos + distance + 1) source

        assignOr token =
            if peek 1 == "=" then
                finishOp Assign 2 state

            else
                finishOp token 1 state
    in
    case Char.fromCode code of
        '.' ->
            if Chars.isDecimalDigit (Text.charAt (state.cursor.pos + 1) source) then
                readNumber state

            else if ecmaVersion >= 6 && peek 1 == "." && peek 2 == "." then
                finishOp Ellipsis 3 state

            else
                finishOp Dot 1 state

        '(' ->
            finishOp ParenL 1 state

        ')' ->
            finishOp ParenR 1 state

        ';' ->
            finishOp Semi 1 state

        ',' ->
            finishOp Comma 1 state

        '[' ->
            finishOp BracketL 1 state

        ']' ->
            finishOp BracketR 1 state

        '{' ->
            finishOp BraceL 1 state

        '}' ->
            finishOp BraceR 1 state

        ':' ->
            finishOp Colon 1 state

        '~' ->
            finishOp Prefix 1 state

        '`' ->
            if ecmaVersion >= 6 then
                finishOp BackQuote 1 state

            else
                unexpectedCharacter state.cursor.pos state

        '"' ->
            finishRead state (Literals.readString state.config state.parsing.strict state.cursor)

        '\'' ->
            finishRead state (Literals.readString state.config state.parsing.strict state.cursor)

        '/' ->
            if state.exprAllowed then
                readRegExp state

            else
                assignOr Slash

        '%' ->
            assignOr Modulo

        '*' ->
            if ecmaVersion >= 7 && peek 1 == "*" then
                if peek 2 == "=" then
                    finishOp Assign 3 state

                else
                    finishOp StarStar 2 state

            else
                assignOr Star

        '^' ->
            assignOr BitwiseXor

        '|' ->
            if peek 1 == "|" then
                finishLogical LogicalOr (peek 2) state

            else
                assignOr BitwiseOr

        '&' ->
            if peek 1 == "&" then
                finishLogical LogicalAnd (peek 2) state

            else
                assignOr BitwiseAnd

        '+' ->
            if peek 1 == "+" then
                finishOp IncDec 2 state

            else
                assignOr PlusMin

        '-' ->
            if peek 1 == "-" then
                if peek 2 == ">" && not state.config.inModule && startsLine state then
                    skipHtmlComment 3 state

                else
                    finishOp IncDec 2 state

            else
                assignOr PlusMin

        '<' ->
            if peek 1 == "<" then
                finishShift 2 (peek 2) state

            else if not state.config.inModule && Text.startsWithAt state.cursor.pos "<!--" source then
                skipHtmlComment 4 state

            else
                finishRelational (peek 1) state

        '>' ->
            if peek 1 == ">" then
                if peek 2 == ">" then
                    finishShift 3 (peek 3) state

                else
                    finishShift 2 (peek 2) state

            else
                finishRelational (peek 1) state

        '=' ->
            if peek 1 == "=" then
                finishEquality (peek 2) state

            else if peek 1 == ">" && ecmaVersion >= 6 then
                finishOp Arrow 2 state

            else
                finishOp Eq 1 state

        '!' ->
            if peek 1 == "=" then
                finishEquality (peek 2) state

            else
                finishOp Prefix 1 state

        '?' ->
            readQuestion (peek 1) (peek 2) state

        '#' ->
            readNumberSign state

        _ ->
            if Chars.isDecimalDigit code then
                readNumber state

            else
                unexpectedCharacter state.cursor.pos state


readNumber : State -> Step ()
readNumber state =
    finishRead state (Literals.readNumber state.config state.parsing.strict state.cursor)


{-| Whether only white space and comments come before the token on its line.
-}
startsLine : State -> Bool
startsLine { config, cursor, last } =
    last.end == 0 || Chars.hasLineBreak last.end cursor.pos config.source


finishLogical : Token -> String -> State -> Step ()
finishLogical token following state =
    if following == "=" && state.config.ecmaVersion >= 12 then
        finishOp Assign 3 state

    else
        finishOp token 2 state


finishShift : Int -> String -> State -> Step ()
finishShift size following state =
    if following == "=" then
        finishOp Assign (size + 1) state

    else
        finishOp BitShift size state


finishRelational : String -> State -> Step ()
finishRelational following state =
    if following == "=" then
        finishOp Relational 2 state

    else
        finishOp Relational 1 state


finishEquality : String -> State -> Step ()
finishEquality following state =
    if following == "=" then
        finishOp Equality 3 state

    else
        finishOp Equality 2 state


readQuestion : String -> String -> State -> Step ()
readQuestion first second state =
    let
        { ecmaVersion } =
            state.config
    in
    if ecmaVersion >= 11 && first == "." && second /= "" && not (String.all Char.isDigit second) then
        finishOp QuestionDot 2 state

    else if ecmaVersion >= 11 && first == "?" then
        finishLogical Coalesce second state

    else
        finishOp Question 1 state


{-| Reads `#name`.
-}
readNumberSign : State -> Step ()
readNumberSign state =
    let
        { config, cursor } =
            state

        pos =
            cursor.pos + 1

        code =
            Text.charAt pos config.source
    in
    if config.ecmaVersion < 13 || code == Text.endOfText then
        unexpectedCharacter cursor.pos state

    else if code == 0x5C || Chars.isIdentifierStart True code then
        case Literals.readWord config cursor.pos pos of
            Ok { text, containsEsc, end } ->
                finishToken PrivateId text NullLiteral containsEsc (Cursor end cursor.line cursor.lineStart) state

            Err failure ->
                State.fail config failure

    else
        unexpectedCharacter pos state


readRegExp : State -> Step ()
readRegExp ({ config, parsing } as state) =
    let
        index =
            case parsing.regExps of
                previous :: _ ->
                    previous.index + 1

                [] ->
                    0
    in
    case Literals.readRegExp config index state.cursor of
        Ok { regExp, end } ->
            -- The flags were read as a word without escapes.
            setParsing { parsing | regExps = regExp :: parsing.regExps } state
                |> finishToken RegExp "" (RegExpLiteral regExp) False end

        Err failure ->
            State.fail config failure


{-| Reads the regular expression whose start the tokenizer took for a division.
-}
rereadRegExp : State -> Step ()
rereadRegExp state =
    let
        { line, lineStart } =
            state.cursor
    in
    readRegExp (startToken state.last (Cursor state.token.start line lineStart) state.parsing.comments state)
