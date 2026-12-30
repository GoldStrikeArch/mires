module Names exposing (checkUnreserved, parseIdentifier, parseLiteral, parseName)

{-| Identifiers, reserved words, and the literals that are one token.
-}

import Ast exposing (Data(..), Node)
import Context exposing (Context)
import Eat
import Scope
import Set
import State exposing (State, Step(..), andThen, finish, raise, then_)
import Token exposing (Token(..))
import Tokenizer exposing (next, nextAfterName)
import Words


{-| Checks that a name is not reserved where it is used.
-}
checkUnreserved : String -> Node -> State -> Step ()
checkUnreserved name { start, end } ({ config, parsing } as state) =
    let
        -- `arguments:` is a label.
        isArguments =
            name == "arguments" && not (start == parsing.statementStart && Eat.is Colon state)
    in
    if Scope.inGenerator state && name == "yield" then
        raise start "Cannot use 'yield' as identifier inside a generator" state

    else if Scope.inAsync state && name == "await" then
        raise start "Cannot use 'await' as identifier inside an async function" state

    else if Scope.inFieldInit state && isArguments then
        raise start "Cannot use 'arguments' in class field initializer" state

    else if Scope.inStaticBlock state && (isArguments || name == "await") then
        raise start ("Cannot use " ++ name ++ " in class static initialization block") state

    else if Set.member name config.words.keywords then
        raise start ("Unexpected keyword '" ++ name ++ "'") state

    else if config.ecmaVersion < 6 && String.contains "\\" (String.slice start end config.source) then
        Good () state

    else if not (Words.isReserved config.words parsing.strict name) then
        Good () state

    else if not (Scope.inAsync state) && name == "await" then
        raise start "Cannot use keyword 'await' outside an async function" state

    else
        raise start ("The keyword '" ++ name ++ "' is reserved") state


{-| Parses a name that is not reserved.
-}
parseIdentifier : State -> Step Node
parseIdentifier state =
    asName state
        |> andThen
            (\name ->
                next
                    >> andThen
                        (\_ after ->
                            let
                                node =
                                    State.finishAt state.token after.last after.config (Identifier name)
                            in
                            checkUnreserved name node after |> then_ (noteAwait name node)
                        )
            )


{-| Notes the first use of `await` as a name, which an async arrow function around it may not have.
-}
noteAwait : String -> Node -> State -> Step Node
noteAwait name node ({ seen } as state) =
    if name == "await" && seen.awaitIdentAt == 0 then
        Good node { state | seen = { seen | awaitIdentAt = node.start } }

    else
        Good node state


{-| Parses any word, as after a dot.
-}
parseName : State -> Step Node
parseName state =
    asName state
        |> andThen (\name -> nextAfterName >> then_ (finish state.token (Identifier name)))


{-| The current word, after a keyword has been turned into a name.
-}
asName : State -> Step String
asName ({ token } as state) =
    if token.type_ == Name then
        Good token.value state

    else
        case Token.word token.type_ of
            Nothing ->
                State.unexpected state

            Just word ->
                Good word { state | token = { token | type_ = Name }, context = contextAfterName state }


{-| The tokenizer opened a context for a class or function, unless the last token was a dot.
-}
contextAfterName : State -> List Context
contextAfterName { config, token, last, context } =
    if token.type_ == KwClass || token.type_ == KwFunction then
        case String.slice last.start last.end config.source of
            "." ->
                context

            "?." ->
                context

            _ ->
                List.drop 1 context

    else
        context


{-| Parses the number, string or regular expression that is the current token.
-}
parseLiteral : State -> Step Node
parseLiteral ({ config, token } as state) =
    next state |> then_ (finish token (LiteralExpression token.literal (String.slice token.start token.end config.source)))
