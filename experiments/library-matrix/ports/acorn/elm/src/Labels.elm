module Labels exposing (canJump, enclose, name, reset)

{-| The labels around a statement, and what `break` and `continue` may go to.
-}

import Ast exposing (Data(..), Node)
import State exposing (Label, LabelKind(..), State, Step(..), raise, setParsing)
import Token exposing (Token(..))


{-| Parses the body of a statement that `break`, and `continue` if it is a loop, may refer to.
-}
enclose : LabelKind -> (State -> Step a) -> State -> Step a
enclose kind =
    within { name = Nothing, kind = kind, statementStart = 0 }


within : Label -> (State -> Step a) -> State -> Step a
within label parse ({ parsing } as state) =
    setParsing { parsing | labels = label :: parsing.labels } state
        |> parse
        |> restore parsing.labels


restore : List Label -> Step a -> Step a
restore labels =
    State.andThen
        (\value ({ parsing } as state) -> Good value (setParsing { parsing | labels = labels } state))


{-| Parses the statement that a label names, at the token behind the colon.
-}
name : Node -> String -> (State -> Step a) -> State -> Step a
name id label parse ({ parsing, token } as state) =
    let
        kind =
            if Token.isLoop token.type_ then
                LoopLabel

            else if token.type_ == KwSwitch then
                SwitchLabel

            else
                PlainLabel

        -- Labels in a row all name the statement after the last one.
        forward labels =
            case labels of
                other :: outer ->
                    if other.statementStart == id.start then
                        { other | statementStart = token.start, kind = kind } :: forward outer

                    else
                        labels

                [] ->
                    []
    in
    if List.any (\other -> other.name == Just label) parsing.labels then
        raise id.start ("Label '" ++ label ++ "' is already declared") state

    else
        setParsing { parsing | labels = forward parsing.labels } state
            |> within { name = Just label, kind = kind, statementStart = token.start } parse


{-| Parses a function body or static block, which cannot jump to what is around it.
-}
reset : (State -> Step a) -> State -> Step a
reset parse ({ parsing } as state) =
    setParsing { parsing | labels = [] } state
        |> parse
        |> restore parsing.labels


{-| Whether a `break` or `continue` has a statement to go to. It may name none.
-}
canJump : { isBreak : Bool } -> Maybe String -> State -> Bool
canJump { isBreak } target { parsing } =
    let
        isTarget label =
            (isBreak || label.kind == LoopLabel)
                && (if target == Nothing then
                        label.kind /= PlainLabel

                    else
                        label.name == target
                   )
    in
    List.any isTarget parsing.labels
