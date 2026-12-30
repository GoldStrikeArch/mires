module Patterns exposing (checkParams, checkPattern, checkTarget, toAssignable, toAssignableParams)

{-| Patterns: converting expressions to them, and checking what they assign to.
-}

import Ast exposing (Data(..), Node, isIdentifier)
import Eat
import Scope exposing (Binding(..))
import Set exposing (Set)
import State exposing (PatternErrors, State, Step(..), andThen, map, raise, then_, traverse)



-- CONVERSION


{-| Turns an expression into the pattern it spells. `isBinding` rules out member expressions.
-}
toAssignable : Bool -> Maybe PatternErrors -> Node -> State -> Step Node
toAssignable isBinding errors node state =
    let
        checkErrors =
            case errors of
                Just collected ->
                    Eat.checkPatternErrors { isAssign = True } collected

                Nothing ->
                    State.pass

        become data =
            { node | data = data }

        invalid pos message =
            raise pos message state
    in
    if state.config.ecmaVersion < 6 then
        checkErrors state |> map (\_ -> node)

    else
        case node.data of
            Identifier name ->
                if Scope.inAsync state && name == "await" then
                    invalid node.start "Cannot use 'await' as identifier inside an async function"

                else
                    Good node state

            ObjectPattern _ ->
                Good node state

            ArrayPattern _ ->
                Good node state

            AssignmentPattern _ ->
                Good node state

            RestElement _ ->
                Good node state

            ObjectExpression properties ->
                checkErrors state
                    |> then_ (traverse (toAssignableProperty isBinding) properties)
                    |> map (ObjectPattern >> become)

            Property property ->
                if property.kind /= "init" then
                    invalid property.key.start "Object pattern can't contain getter or setter"

                else
                    toAssignable isBinding Nothing property.value state
                        |> map (\value -> become (Property { property | value = value }))

            ArrayExpression elements ->
                checkErrors state
                    |> then_ (toAssignableElements isBinding elements)
                    |> map (ArrayPattern >> become)

            SpreadElement argument ->
                toAssignable isBinding Nothing argument state
                    |> andThen
                        (\pattern ->
                            case pattern.data of
                                AssignmentPattern _ ->
                                    raise pattern.start "Rest elements cannot have a default value"

                                _ ->
                                    Good (become (RestElement pattern))
                        )

            AssignmentExpression { operator, left, right } ->
                if operator /= "=" then
                    invalid left.end "Only '=' operator can be used for specifying default value."

                else
                    toAssignable isBinding Nothing left state
                        |> map (\pattern -> become (AssignmentPattern { left = pattern, right = right }))

            ChainExpression _ ->
                invalid node.start "Optional chaining cannot appear in left-hand side"

            MemberExpression _ ->
                if isBinding then
                    invalid node.start "Assigning to rvalue"

                else
                    Good node state

            _ ->
                invalid node.start "Assigning to rvalue"


toAssignableProperty : Bool -> Node -> State -> Step Node
toAssignableProperty isBinding property =
    toAssignable isBinding Nothing property
        >> andThen
            (\pattern ->
                case pattern.data of
                    RestElement argument ->
                        if isPattern argument then
                            State.unexpectedAt argument.start

                        else
                            Good pattern

                    _ ->
                        Good pattern
            )


isPattern : Node -> Bool
isPattern node =
    case node.data of
        ArrayPattern _ ->
            True

        ObjectPattern _ ->
            True

        _ ->
            False


toAssignableElements : Bool -> List (Maybe Node) -> State -> Step (List (Maybe Node))
toAssignableElements isBinding elements =
    let
        convert element =
            case element of
                Just node ->
                    toAssignable isBinding Nothing node >> map Just

                Nothing ->
                    Good Nothing
    in
    traverse convert elements
        >> andThen
            (\patterns ->
                checkRest isBinding (lastOf patterns |> Maybe.andThen identity) >> map (\_ -> patterns)
            )


lastOf : List a -> Maybe a
lastOf list =
    List.head (List.drop (List.length list - 1) list)


{-| ES2015 allows only a name after the dots of a rest binding.
-}
checkRest : Bool -> Maybe Node -> State -> Step ()
checkRest isBinding last state =
    case Maybe.map .data last of
        Just (RestElement argument) ->
            if state.config.ecmaVersion == 6 && isBinding && not (isIdentifier argument) then
                State.unexpectedAt argument.start state

            else
                Good () state

        _ ->
            Good () state


{-| Turns what was parsed in parentheses into the parameters of an arrow function.
-}
toAssignableParams : List Node -> State -> Step (List Node)
toAssignableParams params =
    traverse (toAssignable True Nothing) params
        >> andThen (\patterns -> checkRest True (lastOf patterns) >> map (\_ -> patterns))



-- CHECKS


{-| The names of a parameter list so far, if duplicates are an error.
-}
type alias Names =
    Maybe (Set String)


{-| Checks one target of a binding or an assignment.
-}
checkTarget : Binding -> Node -> State -> Step ()
checkTarget binding node =
    checkTargetWith binding node Nothing >> map (\_ -> ())


checkPattern : Binding -> Node -> State -> Step ()
checkPattern binding node =
    checkPatternWith binding node Nothing >> map (\_ -> ())


checkParams : { allowDuplicates : Bool } -> List Node -> State -> Step ()
checkParams { allowDuplicates } params =
    let
        names =
            if allowDuplicates then
                Nothing

            else
                Just Set.empty
    in
    State.fold (checkInnerPattern Var) params names >> map (\_ -> ())


checkTargetWith : Binding -> Node -> Names -> State -> Step Names
checkTargetWith binding { start, data } names state =
    let
        isBinding =
            binding /= Assignment
    in
    case data of
        Identifier name ->
            if state.parsing.strict && Set.member name state.config.words.strictBind then
                if isBinding then
                    raise start ("Binding " ++ name ++ " in strict mode") state

                else
                    raise start ("Assigning to " ++ name ++ " in strict mode") state

            else if binding == Lexical && name == "let" then
                raise start "let is disallowed as a lexically bound name" state

            else if Maybe.withDefault False (Maybe.map (Set.member name) names) then
                raise start "Argument name clash" state

            else
                Scope.declareName name binding start state |> map (\_ -> Maybe.map (Set.insert name) names)

        ChainExpression _ ->
            raise start "Optional chaining cannot appear in left-hand side" state

        MemberExpression _ ->
            if isBinding then
                raise start "Binding member expression" state

            else
                Good names state

        _ ->
            if isBinding then
                raise start "Binding rvalue" state

            else
                raise start "Assigning to rvalue" state


checkPatternWith : Binding -> Node -> Names -> State -> Step Names
checkPatternWith binding node =
    case node.data of
        ObjectPattern properties ->
            State.fold (checkInnerPattern binding) properties

        ArrayPattern elements ->
            State.fold (checkInnerPattern binding) (List.filterMap identity elements)

        _ ->
            checkTargetWith binding node


checkInnerPattern : Binding -> Node -> Names -> State -> Step Names
checkInnerPattern binding node =
    case node.data of
        Property { value } ->
            checkInnerPattern binding value

        AssignmentPattern { left } ->
            checkPatternWith binding left

        RestElement argument ->
            checkPatternWith binding argument

        _ ->
            checkPatternWith binding node
