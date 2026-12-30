module PrivateNames exposing (declareElement, enterClassBody, exitClassBody, parsePrivateName)

{-| Private names. A class body declares them in any order, so uses are checked at its end.
-}

import Ast exposing (Data(..), Node)
import Dict
import State exposing (PrivateNames, State, Step(..), finish, raise, setParsing, then_)
import Token exposing (Token(..))
import Tokenizer exposing (next)


enterClassBody : State -> State
enterClassBody ({ parsing } as state) =
    setParsing { parsing | privateNames = { declared = Dict.empty, used = [] } :: parsing.privateNames } state


{-| Passes the names this class did not declare on to the class around it.
-}
exitClassBody : State -> Step ()
exitClassBody ({ parsing } as state) =
    case parsing.privateNames of
        [] ->
            Good () state

        { declared, used } :: outer ->
            let
                undeclared =
                    List.filter (\{ name } -> not (Dict.member name declared)) used
            in
            case ( outer, List.reverse undeclared ) of
                ( [], first :: _ ) ->
                    raiseUndeclared first state

                ( [], [] ) ->
                    Good () (setParsing { parsing | privateNames = [] } state)

                ( parent :: others, _ ) ->
                    Good () (setParsing { parsing | privateNames = { parent | used = undeclared ++ parent.used } :: others } state)


raiseUndeclared : { name : String, pos : Int } -> State -> Step a
raiseUndeclared { name, pos } =
    raise pos ("Private field '#" ++ name ++ "' must be declared in an enclosing class")


{-| Declares the private name of an element. A getter and a setter may share one if both or neither are
static.
-}
declareElement : Node -> State -> Step ()
declareElement element state =
    case element.data of
        MethodDefinition { kind, static, key } ->
            if kind == "get" || kind == "set" then
                declareKey key (Just { kind = kind, static = static }) state

            else
                declareKey key Nothing state

        PropertyDefinition { key } ->
            declareKey key Nothing state

        _ ->
            Good () state


declareKey : Node -> Maybe { kind : String, static : Bool } -> State -> Step ()
declareKey key accessor ({ parsing } as state) =
    case ( key.data, parsing.privateNames ) of
        ( PrivateIdentifier name, names :: outer ) ->
            let
                declare declared =
                    Good () (setParsing { parsing | privateNames = { names | declared = Dict.insert name declared names.declared } :: outer } state)
            in
            case ( Dict.get name names.declared, accessor ) of
                ( Nothing, _ ) ->
                    declare accessor

                ( Just (Just other), Just { kind, static } ) ->
                    if other.kind /= kind && other.static == static then
                        declare Nothing

                    else
                        raiseRedeclared name key.start state

                _ ->
                    raiseRedeclared name key.start state

        _ ->
            Good () state


raiseRedeclared : String -> Int -> State -> Step a
raiseRedeclared name pos =
    raise pos ("Identifier '#" ++ name ++ "' has already been declared")


{-| Parses `#name`.
-}
parsePrivateName : State -> Step Node
parsePrivateName ({ token } as state) =
    if token.type_ /= PrivateId then
        State.unexpected state

    else
        next state
            |> then_ (use { name = token.value, pos = token.start })
            |> then_ (finish token (PrivateIdentifier token.value))


use : { name : String, pos : Int } -> State -> Step ()
use name ({ parsing } as state) =
    case parsing.privateNames of
        [] ->
            raiseUndeclared name state

        names :: outer ->
            Good () (setParsing { parsing | privateNames = { names | used = name :: names.used } :: outer } state)
