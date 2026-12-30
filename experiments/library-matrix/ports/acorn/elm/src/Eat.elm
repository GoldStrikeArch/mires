module Eat exposing
    ( canInsertSemicolon
    , checkDefaultValues
    , checkExpressionErrors
    , checkPatternErrors
    , commaSeparated
    , expect
    , expectContextual
    , hasExpressionErrors
    , ifEaten
    , is
    , isContextual
    , optional
    , semicolon
    )

{-| What every part of the grammar does with the current token and the collected errors.
-}

import State exposing (Loop(..), PatternErrors, State, Step(..), failIf, map, raise, then_)
import Token exposing (Token(..))
import Tokenizer exposing (next)


is : Token -> State -> Bool
is token state =
    state.token.type_ == token


{-| Moves behind the token and goes on with the first parser, or else with the second.
-}
ifEaten : Token -> (State -> Step a) -> (State -> Step a) -> State -> Step a
ifEaten token present absent state =
    if state.token.type_ == token then
        next state |> then_ present

    else
        absent state


{-| Moves behind the token if it is there.
-}
optional : Token -> State -> Step Bool
optional token =
    ifEaten token (Good True) (Good False)


expect : Token -> State -> Step ()
expect token state =
    if state.token.type_ == token then
        next state

    else
        State.unexpected state


isContextual : String -> State -> Bool
isContextual name { token } =
    token.type_ == Name && token.value == name && not token.containsEsc


expectContextual : String -> State -> Step ()
expectContextual name state =
    if isContextual name state then
        next state

    else
        State.unexpected state


canInsertSemicolon : State -> Bool
canInsertSemicolon state =
    state.token.type_ == Eof || state.token.type_ == BraceR || State.lineBreakBefore state


semicolon : State -> Step ()
semicolon state =
    if state.token.type_ == Semi then
        next state

    else if canInsertSemicolon state then
        Good () state

    else
        State.unexpected state


{-| Parses the items up to the closing token, which it moves behind. An item that must be the last one
closes the list itself.
-}
commaSeparated :
    { close : Token, allowTrailingComma : Bool }
    -> (a -> State -> Step (Loop a a))
    -> a
    -> State
    -> Step a
commaSeparated { close, allowTrailingComma } parseItem start =
    let
        end value state =
            next state |> map (\_ -> Done value)

        advance value =
            parseItem value
                >> map
                    (\item ->
                        case item of
                            Continue more ->
                                Continue ( more, False )

                            Done result ->
                                Done result
                    )

        step ( value, isFirst ) state =
            if is close state then
                end value state

            else if isFirst then
                advance value state

            else
                expect Comma state
                    |> then_
                        (\after ->
                            if allowTrailingComma && is close after then
                                end value after

                            else
                                advance value after
                        )
    in
    State.loop step ( start, True )



-- COLLECTED ERRORS


checkPatternErrors : { isAssign : Bool } -> PatternErrors -> State -> Step ()
checkPatternErrors { isAssign } errors state =
    if errors.trailingComma > -1 then
        raise errors.trailingComma "Comma is not permitted after the rest element" state

    else if isAssign && errors.parenthesizedAssign > -1 then
        raise errors.parenthesizedAssign "Assigning to rvalue" state

    else if not isAssign && errors.parenthesizedBind > -1 then
        raise errors.parenthesizedBind "Parenthesized pattern" state

    else
        Good () state


hasExpressionErrors : State -> Bool
hasExpressionErrors state =
    case state.errors of
        Just { shorthandAssign, doubleProto } ->
            shorthandAssign >= 0 || doubleProto >= 0

        Nothing ->
            False


checkExpressionErrors : PatternErrors -> State -> Step ()
checkExpressionErrors { shorthandAssign, doubleProto } state =
    if shorthandAssign >= 0 then
        raise shorthandAssign "Shorthand property assignments are valid only in destructuring patterns" state

    else if doubleProto >= 0 then
        raise doubleProto "Redefinition of __proto__ property" state

    else
        Good () state


{-| Parameters may not have `yield` or `await` expressions in their default values.
-}
checkDefaultValues : State -> Step ()
checkDefaultValues ({ seen } as state) =
    failIf (seen.yieldAt > 0 && (seen.awaitAt == 0 || seen.yieldAt < seen.awaitAt))
        seen.yieldAt
        "Yield expression cannot be a default value"
        state
        |> then_ (failIf (seen.awaitAt > 0) seen.awaitAt "Await expression cannot be a default value")
