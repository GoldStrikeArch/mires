module Properties exposing (Defined, checkAccessor, checkClash, noneDefined)

{-| The checks of the properties of an object literal, and of accessors.
-}

import Ast exposing (Data(..), Literal(..), Node)
import Dict exposing (Dict)
import State exposing (State, Step(..), raise, setErrors)


{-| What an object literal has defined so far. The names are used before ES2015, where no property may be
defined twice.
-}
type alias Defined =
    { proto : Bool, names : Dict String Definitions }


type alias Definitions =
    { init : Bool, get : Bool, set : Bool }


noneDefined : Defined
noneDefined =
    { proto = False, names = Dict.empty }


checkClash : Node -> Defined -> State -> Step Defined
checkClash node defined state =
    case node.data of
        Property { kind, method, shorthand, computed, key } ->
            case propertyName key of
                Just name ->
                    if state.config.ecmaVersion < 6 then
                        checkRedefinition kind name key defined state

                    else if name == "__proto__" && kind == "init" && not (computed || method || shorthand) then
                        checkProto key defined state

                    else
                        Good defined state

                Nothing ->
                    Good defined state

        _ ->
            Good defined state


propertyName : Node -> Maybe String
propertyName key =
    case key.data of
        Identifier name ->
            Just name

        LiteralExpression (StringLiteral name) _ ->
            Just name

        LiteralExpression (NumberLiteral number) _ ->
            Just (String.fromFloat number)

        _ ->
            Nothing


checkProto : Node -> Defined -> State -> Step Defined
checkProto key defined state =
    if not defined.proto then
        Good { defined | proto = True } state

    else
        case state.errors of
            Nothing ->
                raise key.start "Redefinition of __proto__ property" state

            Just errors ->
                if errors.doubleProto < 0 then
                    Good defined (setErrors (Just { errors | doubleProto = key.start }) state)

                else
                    Good defined state


checkRedefinition : String -> String -> Node -> Defined -> State -> Step Defined
checkRedefinition kind name key defined state =
    let
        { init, get, set } =
            Dict.get name defined.names |> Maybe.withDefault (Definitions False False False)

        ( isRedefinition, definitions ) =
            case kind of
                "init" ->
                    ( (state.parsing.strict && init) || get || set, Definitions True get set )

                "get" ->
                    ( init || get, Definitions init True set )

                _ ->
                    ( init || set, Definitions init get True )
    in
    if isRedefinition then
        raise key.start "Redefinition of property" state

    else
        Good { defined | names = Dict.insert name definitions defined.names } state


{-| Checks the parameters of a getter or setter.
-}
checkAccessor : String -> Node -> State -> Step ()
checkAccessor kind value state =
    case ( kind, parameters value ) of
        ( "get", [] ) ->
            Good () state

        ( "get", _ ) ->
            raise value.start "getter should have no params" state

        ( "set", [ parameter ] ) ->
            case parameter.data of
                RestElement _ ->
                    raise parameter.start "Setter cannot use rest params" state

                _ ->
                    Good () state

        ( "set", _ ) ->
            raise value.start "setter should have exactly one param" state

        _ ->
            Good () state


parameters : Node -> List Node
parameters function =
    case function.data of
        FunctionExpression { params } ->
            params

        _ ->
            []
