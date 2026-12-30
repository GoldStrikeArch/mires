module Scope exposing
    ( Binding(..)
    , allowDirectSuper
    , allowNewDotTarget
    , allowSuper
    , allowUsing
    , canAwait
    , checkLocalExport
    , checkUndefinedExports
    , declareName
    , enter
    , exit
    , inAsync
    , inFieldInit
    , inFunction
    , inGenerator
    , inStaticBlock
    , strictFunctionBinding
    )

{-| The scope stack: declarations, and what the scope around the current position permits.
-}

import Dict
import State exposing (Scope, ScopeKind(..), State, Step(..), setParsing)


enter : ScopeKind -> State -> State
enter kind ({ parsing } as state) =
    setParsing { parsing | scopes = Scope kind [] [] [] :: parsing.scopes } state


exit : State -> State
exit ({ parsing } as state) =
    setParsing { parsing | scopes = List.drop 1 parsing.scopes } state



-- WHAT IS PERMITTED


{-| Whether `var` declarations and `await` belong to the scope.
-}
isVarScope : ScopeKind -> Bool
isVarScope kind =
    case kind of
        TopScope ->
            True

        FunctionScope _ ->
            True

        StaticBlockScope ->
            True

        _ ->
            False


varScope : State -> ScopeKind
varScope state =
    nearest (\kind -> isVarScope kind || kind == FieldInitScope) state.parsing.scopes


{-| The scope that `this` and `super` refer to.
-}
thisScope : State -> ScopeKind
thisScope state =
    let
        hasThis kind =
            case kind of
                FunctionScope { arrow } ->
                    not arrow

                _ ->
                    isVarScope kind || kind == FieldInitScope
    in
    nearest hasThis state.parsing.scopes


nearest : (ScopeKind -> Bool) -> List Scope -> ScopeKind
nearest isMatch scopes =
    case scopes of
        [] ->
            TopScope

        { kind } :: outer ->
            if isMatch kind then
                kind

            else
                nearest isMatch outer


inFunction : State -> Bool
inFunction state =
    case varScope state of
        FunctionScope _ ->
            True

        _ ->
            False


inGenerator : State -> Bool
inGenerator state =
    case varScope state of
        FunctionScope { generator } ->
            generator

        _ ->
            False


inAsync : State -> Bool
inAsync state =
    case varScope state of
        FunctionScope { async } ->
            async

        _ ->
            False


inStaticBlock : State -> Bool
inStaticBlock state =
    varScope state == StaticBlockScope


inFieldInit : State -> Bool
inFieldInit state =
    thisScope state == FieldInitScope


allowSuper : State -> Bool
allowSuper state =
    case thisScope state of
        FunctionScope function ->
            function.allowSuper

        TopScope ->
            False

        _ ->
            True


allowDirectSuper : State -> Bool
allowDirectSuper state =
    case thisScope state of
        FunctionScope function ->
            function.allowDirectSuper

        _ ->
            False


canAwait : State -> Bool
canAwait state =
    let
        decides kind =
            case kind of
                FunctionScope _ ->
                    True

                _ ->
                    kind == StaticBlockScope || kind == FieldInitScope
    in
    case nearest decides state.parsing.scopes of
        FunctionScope { async } ->
            async

        TopScope ->
            state.config.inModule && state.config.ecmaVersion >= 13

        _ ->
            False


allowNewDotTarget : State -> Bool
allowNewDotTarget state =
    let
        allows { kind } =
            case kind of
                FunctionScope { arrow } ->
                    not arrow

                _ ->
                    kind == StaticBlockScope || kind == FieldInitScope
    in
    List.any allows state.parsing.scopes


allowUsing : State -> Bool
allowUsing state =
    case List.map .kind (List.take 1 state.parsing.scopes) of
        [ SwitchScope ] ->
            False

        [ TopScope ] ->
            state.config.inModule

        _ ->
            True


treatsFunctionsAsVar : Bool -> Scope -> Bool
treatsFunctionsAsVar inModule { kind } =
    case kind of
        FunctionScope _ ->
            True

        TopScope ->
            not inModule

        _ ->
            False



-- DECLARATIONS


type Binding
    = Assignment
    | Var
    | Lexical
    | FunctionName
    | SimpleCatch
      -- A function's name as seen inside the function, which declares nothing.
    | Outside


{-| How a strict, async or generator function declaration binds its name.
-}
strictFunctionBinding : State -> Binding
strictFunctionBinding { config, parsing } =
    if List.any (treatsFunctionsAsVar config.inModule) (List.take 1 parsing.scopes) then
        Var

    else
        Lexical


declareName : String -> Binding -> Int -> State -> Step ()
declareName name binding pos ({ config, parsing } as state) =
    let
        declared scopes =
            Good () (setParsing { parsing | scopes = scopes, undefinedExports = remainingExports scopes } state)

        remainingExports scopes =
            if config.inModule && binding /= FunctionName && binding /= SimpleCatch && reachesTop binding scopes then
                Dict.remove name parsing.undefinedExports

            else
                parsing.undefinedExports
    in
    case ( binding, parsing.scopes ) of
        ( Lexical, scope :: outer ) ->
            if List.member name scope.lexical || List.member name scope.functions || List.member name scope.var then
                raiseRedeclared name pos state

            else
                declared ({ scope | lexical = name :: scope.lexical } :: outer)

        ( SimpleCatch, scope :: outer ) ->
            declared ({ scope | lexical = name :: scope.lexical } :: outer)

        ( FunctionName, scope :: outer ) ->
            if
                List.member name scope.lexical
                    || (not (treatsFunctionsAsVar config.inModule scope) && List.member name scope.var)
            then
                raiseRedeclared name pos state

            else
                declared ({ scope | functions = name :: scope.functions } :: outer)

        ( Var, scopes ) ->
            case declareVar config.inModule name scopes of
                Just changed ->
                    declared changed

                Nothing ->
                    raiseRedeclared name pos state

        _ ->
            Good () state


raiseRedeclared : String -> Int -> State -> Step ()
raiseRedeclared name pos =
    State.raise pos ("Identifier '" ++ name ++ "' has already been declared")


{-| Whether a declaration gets to the top scope.
-}
reachesTop : Binding -> List Scope -> Bool
reachesTop binding scopes =
    case scopes of
        { kind } :: outer ->
            kind == TopScope || (binding == Var && not (isVarScope kind) && reachesTop binding outer)

        [] ->
            False


{-| Declares the name in every scope up to the function's, if it can be.
-}
declareVar : Bool -> String -> List Scope -> Maybe (List Scope)
declareVar inModule name scopes =
    case scopes of
        [] ->
            Just []

        scope :: outer ->
            if
                (List.member name scope.lexical && not (isCatchParameter name scope))
                    || (not (treatsFunctionsAsVar inModule scope) && List.member name scope.functions)
            then
                Nothing

            else if isVarScope scope.kind then
                Just ({ scope | var = name :: scope.var } :: outer)

            else
                declareVar inModule name outer |> Maybe.map ((::) { scope | var = name :: scope.var })


{-| The parameter is the first name in the scope of its `catch` clause.
-}
isCatchParameter : String -> Scope -> Bool
isCatchParameter name { kind, lexical } =
    kind == SimpleCatchScope && List.drop (List.length lexical - 1) lexical == [ name ]



-- EXPORTS


{-| Notes an export of a name that the module has not declared so far. Noting it again keeps its place
in the order.
-}
checkLocalExport : String -> Int -> State -> State
checkLocalExport name pos ({ parsing } as state) =
    let
        isDeclared scope =
            scope.kind == TopScope && (List.member name scope.lexical || List.member name scope.var)

        order =
            Dict.get name parsing.undefinedExports |> Maybe.map .order |> Maybe.withDefault pos
    in
    if List.any isDeclared parsing.scopes then
        state

    else
        setParsing { parsing | undefinedExports = Dict.insert name { order = order, pos = pos } parsing.undefinedExports } state


{-| Reports the export without a declaration that was noted first.
-}
checkUndefinedExports : State -> Step ()
checkUndefinedExports state =
    case List.sortBy (Tuple.second >> .order) (Dict.toList state.parsing.undefinedExports) of
        ( name, { pos } ) :: _ ->
            State.raise pos ("Export '" ++ name ++ "' is not defined") state

        [] ->
            Good () state
