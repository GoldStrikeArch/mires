module State exposing
    ( Comment
    , Config
    , Cursor
    , Failure
    , ForInit(..)
    , Label
    , LabelKind(..)
    , Loop(..)
    , Parsing
    , PatternErrors
    , PrivateNames
    , Scope
    , ScopeKind(..)
    , Seen
    , State
    , Step(..)
    , SyntaxError
    , TokenInfo
    , andThen
    , commentSpan
    , fail
    , failIf
    , finish
    , finishAt
    , fold
    , initial
    , lineBreakBefore
    , loop
    , map
    , modify
    , noErrors
    , pass
    , position
    , raise
    , setErrors
    , setParsing
    , setSeen
    , then_
    , traverse
    , unexpected
    , unexpectedAt
    , withErrors
    , withoutErrors
    )

{-| The state that parsing passes along, and how steps are put together.

`{ record | .. }` copies a record field by field, so what changes with each token is apart from what
changes with a scope or a statement, and the updates that every token or expression needs are written as
whole records.

-}

import Ast exposing (Data, Node, Position, RegExp)
import Chars
import Context exposing (Context)
import Dict exposing (Dict)
import Token exposing (Token)
import Words exposing (Words)


{-| The input and its options. An `ecmaVersion` is 3, 5, 6 for ES2015 and so on.
-}
type alias Config =
    { source : String
    , length : Int
    , ecmaVersion : Int
    , inModule : Bool
    , locations : Bool
    , ranges : Bool
    , comments : Bool
    , words : Words
    }


type alias State =
    { config : Config
    , cursor : Cursor
    , token : TokenInfo
    , last : TokenInfo
    , context : List Context
    , exprAllowed : Bool
    , arrow : { at : Int, inForAwait : Bool }
    , errors : Maybe PatternErrors
    , seen : Seen
    , parsing : Parsing
    }


{-| Where reading goes on: behind the current token.
-}
type alias Cursor =
    { pos : Int, line : Int, lineStart : Int }


{-| `value` is the text of a word, an operator, a string or a template element. `containsEsc` tells
whether the last word had an escape in it.
-}
type alias TokenInfo =
    { type_ : Token
    , value : String
    , literal : Ast.Literal
    , containsEsc : Bool
    , start : Int
    , end : Int
    , startLoc : Position
    , endLoc : Position
    }


{-| Positions of what is valid in a pattern or in an expression but not in both, or -1. The state has
none where the caller knows that the expression is not going to be a pattern.
-}
type alias PatternErrors =
    { shorthandAssign : Int
    , trailingComma : Int
    , parenthesizedAssign : Int
    , parenthesizedBind : Int
    , doubleProto : Int
    }


noErrors : PatternErrors
noErrors =
    { shorthandAssign = -1, trailingComma = -1, parenthesizedAssign = -1, parenthesizedBind = -1, doubleProto = -1 }


{-| Where `yield`, `await` and the identifier `await` were seen, or 0, for the functions they turn out
to be parameters of.
-}
type alias Seen =
    { yieldAt : Int, awaitAt : Int, awaitIdentAt : Int }


type alias Parsing =
    { strict : Bool
    , statementStart : Int
    , labels : List Label
    , scopes : List Scope
    , undefinedExports : Dict String { order : Int, pos : Int }
    , privateNames : List PrivateNames
    , comments : List Comment
    , regExps : List RegExp
    }


type LabelKind
    = PlainLabel
    | LoopLabel
    | SwitchLabel


{-| The label a loop or a `switch` sets itself has no name.
-}
type alias Label =
    { name : Maybe String, kind : LabelKind, statementStart : Int }


type ScopeKind
    = TopScope
    | FunctionScope { async : Bool, generator : Bool, arrow : Bool, allowSuper : Bool, allowDirectSuper : Bool }
    | BlockScope
    | SwitchScope
    | SimpleCatchScope
    | StaticBlockScope
    | FieldInitScope


type alias Scope =
    { kind : ScopeKind, var : List String, lexical : List String, functions : List String }


{-| `declared` maps a name to the kind of the accessor it is so far, or to `Nothing`.
-}
type alias PrivateNames =
    { declared : Dict String (Maybe { kind : String, static : Bool })
    , used : List { name : String, pos : Int }
    }


type alias Comment =
    { block : Bool, start : Cursor, end : Cursor, text : String }


{-| Whether `in` ends the expression, as in the head of a `for` loop.
-}
type ForInit
    = NotFor
    | ForHead
    | ForAwaitHead


initial : Config -> State
initial config =
    let
        token =
            { type_ = Token.Eof
            , value = ""
            , literal = Ast.NullLiteral
            , containsEsc = False
            , start = 0
            , end = 0
            , startLoc = Position 1 0
            , endLoc = Position 1 0
            }
    in
    { config = config
    , cursor = Cursor 0 1 0
    , token = token
    , last = token
    , context = [ Context.BraceStat ]
    , exprAllowed = True
    , arrow = { at = -1, inForAwait = False }
    , errors = Nothing
    , seen = Seen 0 0 0
    , parsing =
        { strict = False
        , statementStart = 0
        , labels = []
        , scopes = [ Scope TopScope [] [] [] ]
        , undefinedExports = Dict.empty
        , privateNames = []
        , comments = []
        , regExps = []
        }
    }


setParsing : Parsing -> State -> State
setParsing parsing state =
    { config = state.config
    , cursor = state.cursor
    , token = state.token
    , last = state.last
    , context = state.context
    , exprAllowed = state.exprAllowed
    , arrow = state.arrow
    , errors = state.errors
    , seen = state.seen
    , parsing = parsing
    }



-- STEPS


type Step a
    = Good a State
    | Bad SyntaxError


type alias SyntaxError =
    { message : String, pos : Int, loc : Position, raisedAt : Int }


type Loop state a
    = Continue state
    | Done a


andThen : (a -> State -> Step b) -> Step a -> Step b
andThen continue step =
    case step of
        Good value state ->
            continue value state

        Bad error ->
            Bad error


{-| `andThen` where the first value does not matter.
-}
then_ : (State -> Step b) -> Step a -> Step b
then_ continue step =
    case step of
        Good _ state ->
            continue state

        Bad error ->
            Bad error


map : (a -> b) -> Step a -> Step b
map change step =
    case step of
        Good value state ->
            Good (change value) state

        Bad error ->
            Bad error


modify : (State -> State) -> State -> Step ()
modify change state =
    Good () (change state)


loop : (state -> State -> Step (Loop state a)) -> state -> State -> Step a
loop body value state =
    case body value state of
        Good (Continue next) after ->
            loop body next after

        Good (Done result) after ->
            Good result after

        Bad error ->
            Bad error


traverse : (a -> State -> Step b) -> List a -> State -> Step (List b)
traverse change items =
    loop
        (\( rest, done ) ->
            case rest of
                [] ->
                    Good (Done (List.reverse done))

                item :: others ->
                    change item >> map (\result -> Continue ( others, result :: done ))
        )
        ( items, [] )


fold : (a -> b -> State -> Step b) -> List a -> b -> State -> Step b
fold step items value state =
    case items of
        [] ->
            Good value state

        item :: others ->
            case step item value state of
                Good next after ->
                    fold step others next after

                Bad error ->
                    Bad error


pass : State -> Step ()
pass =
    Good ()



-- ERRORS


{-| An error on the way through a token, which has no state yet. `raisedAt` is where reading stopped.
-}
type alias Failure =
    { raisedAt : Int, pos : Int, message : String }


fail : Config -> Failure -> Step a
fail { source } { raisedAt, pos, message } =
    let
        loc =
            lineInfo source pos 1 0
    in
    Bad
        { message = message ++ " (" ++ String.fromInt loc.line ++ ":" ++ String.fromInt loc.column ++ ")"
        , pos = pos
        , loc = loc
        , raisedAt = raisedAt
        }


lineInfo : String -> Int -> Int -> Int -> Position
lineInfo source pos line lineStart =
    case Chars.nextLineBreak lineStart pos source of
        Just next ->
            lineInfo source pos (line + 1) next

        Nothing ->
            Position line (pos - lineStart)


raise : Int -> String -> State -> Step a
raise pos message state =
    fail state.config { raisedAt = state.cursor.pos, pos = pos, message = message }


failIf : Bool -> Int -> String -> State -> Step ()
failIf failed pos message state =
    if failed then
        raise pos message state

    else
        Good () state


unexpectedAt : Int -> State -> Step a
unexpectedAt pos =
    raise pos "Unexpected token"


unexpected : State -> Step a
unexpected state =
    unexpectedAt state.token.start state


setErrors : Maybe PatternErrors -> State -> State
setErrors errors state =
    { config = state.config
    , cursor = state.cursor
    , token = state.token
    , last = state.last
    , context = state.context
    , exprAllowed = state.exprAllowed
    , arrow = state.arrow
    , errors = errors
    , seen = state.seen
    , parsing = state.parsing
    }


setSeen : Seen -> State -> State
setSeen seen state =
    { config = state.config
    , cursor = state.cursor
    , token = state.token
    , last = state.last
    , context = state.context
    , exprAllowed = state.exprAllowed
    , arrow = state.arrow
    , errors = state.errors
    , seen = seen
    , parsing = state.parsing
    }


{-| Collects the errors of a pattern or expression apart from those of what is around it.
-}
withErrors : (State -> Step a) -> State -> Step ( a, PatternErrors )
withErrors parse state =
    case parse (setErrors (Just noErrors) state) of
        Good value after ->
            Good ( value, Maybe.withDefault noErrors after.errors ) (setErrors state.errors after)

        Bad error ->
            Bad error


{-| Parses what cannot be a pattern.
-}
withoutErrors : (State -> Step a) -> State -> Step a
withoutErrors parse state =
    case state.errors of
        Nothing ->
            parse state

        Just _ ->
            case parse (setErrors Nothing state) of
                Good value after ->
                    Good value (setErrors state.errors after)

                Bad error ->
                    Bad error



-- POSITIONS


position : Config -> Cursor -> Position
position config { pos, line, lineStart } =
    if config.locations then
        Position line (pos - lineStart)

    else
        nowhere


nowhere : Position
nowhere =
    Position 0 0


{-| Makes a node that starts at a token and ends with the last one.
-}
finish : { a | start : Int, startLoc : Position } -> Data -> State -> Step Node
finish at data state =
    Good (finishAt at state.last state.config data) state


finishAt : { a | start : Int, startLoc : Position } -> { b | end : Int, endLoc : Position } -> Config -> Data -> Node
finishAt { start, startLoc } { end, endLoc } { locations, ranges } data =
    { start = start
    , end = end
    , loc =
        if locations then
            Just { start = startLoc, end = endLoc }

        else
            Nothing
    , range =
        if ranges then
            Just ( start, end )

        else
            Nothing
    , data = data
    }


{-| What a comment and a node have in common.
-}
commentSpan : Config -> Comment -> { start : Int, end : Int, loc : Maybe Ast.Location, range : Maybe ( Int, Int ) }
commentSpan config { start, end } =
    { start = start.pos
    , end = end.pos
    , loc =
        if config.locations then
            Just { start = position config start, end = position config end }

        else
            Nothing
    , range =
        if config.ranges then
            Just ( start.pos, end.pos )

        else
            Nothing
    }


lineBreakBefore : State -> Bool
lineBreakBefore { config, token, last } =
    Chars.hasLineBreak last.end token.start config.source
