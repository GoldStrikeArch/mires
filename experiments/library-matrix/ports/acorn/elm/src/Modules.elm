module Modules exposing (parseExport, parseImport)

{-| Import and export declarations.
-}

import Ast exposing (Data(..), Literal(..), Node)
import Eat exposing (commaSeparated, expect, expectContextual, is, isContextual, semicolon)
import Grammar exposing (FunctionKind(..), parseAssign, parseClassDeclaration, parseFunction, parseStatement)
import Lookahead
import Names exposing (checkUnreserved, parseIdentifier, parseLiteral, parseName)
import Patterns exposing (checkTarget)
import Scope exposing (Binding(..))
import Set exposing (Set)
import State exposing (ForInit(..), Loop(..), State, Step(..), TokenInfo, andThen, finish, map, raise, then_, unexpected)
import Text
import Token exposing (Token(..))
import Tokenizer exposing (next)


{-| The names that the module exports so far.
-}
type alias Exports =
    Set String



-- EXPORTS


parseExport : Exports -> State -> Step ( Node, Exports )
parseExport exports ({ token } as state) =
    let
        parseAfterKeyword after =
            if is Star after then
                next after |> then_ (parseExportAll token exports)

            else if is KwDefault after then
                next after
                    |> then_ (addExport "default" after.token.start exports)
                    |> andThen
                        (\names ->
                            parseDefault
                                >> andThen (ExportDefaultDeclaration >> finish token)
                                >> map (\node -> ( node, names ))
                        )

            else if startsDeclaration after then
                parseExportedDeclaration token exports after

            else
                parseExportList token exports after
    in
    next state |> then_ parseAfterKeyword


parseExportAll : TokenInfo -> Exports -> State -> Step ( Node, Exports )
parseExportAll at exports state =
    let
        parseAlias =
            if state.config.ecmaVersion >= 11 && isContextual "as" state then
                next state
                    |> then_ parseModuleName
                    |> andThen
                        (\name after ->
                            addExport (nameOf name) after.last.start exports after
                                |> map (\names -> ( Just name, names ))
                        )

            else
                Good ( Nothing, exports ) state
    in
    parseAlias
        |> andThen
            (\( exported, names ) ->
                expectContextual "from"
                    >> then_ parseSource
                    >> andThen
                        (\( source, attributes ) ->
                            semicolon
                                >> then_ (finish at (ExportAllDeclaration { exported = exported, source = source, attributes = attributes }))
                        )
                    >> map (\node -> ( node, names ))
            )


startsDeclaration : State -> Bool
startsDeclaration state =
    case state.token.type_ of
        KwVar ->
            True

        KwConst ->
            True

        KwClass ->
            True

        KwFunction ->
            True

        _ ->
            Lookahead.isLet False state || Lookahead.isAsyncFunction state


parseExportedDeclaration : TokenInfo -> Exports -> State -> Step ( Node, Exports )
parseExportedDeclaration at exports state =
    parseStatement state
        |> andThen
            (\declaration ->
                addDeclared declaration exports
                    >> andThen
                        (\names ->
                            finish at
                                (ExportNamedDeclaration
                                    { declaration = Just declaration, specifiers = [], source = Nothing, attributes = [] }
                                )
                                >> map (\node -> ( node, names ))
                        )
            )


parseDefault : State -> Step Node
parseDefault ({ token } as state) =
    if is KwFunction state then
        next state |> then_ (parseFunction token ExportDefault False)

    else if Lookahead.isAsyncFunction state then
        next state |> then_ next |> then_ (parseFunction token ExportDefault True)

    else if is KwClass state then
        parseClassDeclaration { needsName = False } state

    else
        parseAssign NotFor state |> andThen (\declaration -> semicolon >> map (\_ -> declaration))


{-| Parses `export { .. }`, with or without a source.
-}
parseExportList : TokenInfo -> Exports -> State -> Step ( Node, Exports )
parseExportList at exports state =
    let
        parseEnd specifiers after =
            if isContextual "from" after then
                next after |> then_ parseSource |> map (Tuple.mapFirst Just)

            else
                State.fold (\specifier _ -> checkLocal specifier) specifiers () after
                    |> map (\_ -> ( Nothing, [] ))
    in
    parseBraced parseExportSpecifier ( [], exports ) state
        |> andThen
            (\( reversed, names ) ->
                let
                    specifiers =
                        List.reverse reversed
                in
                parseEnd specifiers
                    >> andThen
                        (\( source, attributes ) ->
                            semicolon
                                >> then_
                                    (finish at
                                        (ExportNamedDeclaration
                                            { declaration = Nothing
                                            , specifiers = specifiers
                                            , source = source
                                            , attributes = attributes
                                            }
                                        )
                                    )
                        )
                    >> map (\node -> ( node, names ))
            )


parseExportSpecifier : ( List Node, Exports ) -> State -> Step ( List Node, Exports )
parseExportSpecifier ( specifiers, exports ) ({ token } as state) =
    let
        parseExported local after =
            if isContextual "as" after then
                next after |> then_ parseModuleName |> map (Tuple.pair local)

            else
                Good ( local, local ) after
    in
    parseModuleName state
        |> andThen parseExported
        |> andThen
            (\( local, exported ) ->
                addExport (nameOf exported) exported.start exports
                    >> andThen
                        (\names ->
                            finish token (ExportSpecifier { local = local, exported = exported })
                                >> map (\specifier -> ( specifier :: specifiers, names ))
                        )
            )


{-| Checks the name of the module that a specifier exports.
-}
checkLocal : Node -> State -> Step ()
checkLocal specifier =
    case specifier.data of
        ExportSpecifier { local } ->
            case local.data of
                Identifier name ->
                    checkUnreserved name local >> then_ (State.modify (Scope.checkLocalExport name local.start))

                _ ->
                    raise local.start "A string literal cannot be used as an exported binding without `from`."

        _ ->
            State.pass


addExport : String -> Int -> Exports -> State -> Step Exports
addExport name pos exports state =
    if Set.member name exports then
        raise pos ("Duplicate export '" ++ name ++ "'") state

    else
        Good (Set.insert name exports) state


addDeclared : Node -> Exports -> State -> Step Exports
addDeclared declaration =
    case declaration.data of
        VariableDeclaration { declarations } ->
            State.fold addPattern (List.filterMap declaratorId declarations)

        FunctionDeclaration { id } ->
            addOptionalPattern id

        ClassDeclaration { id } ->
            addOptionalPattern id

        _ ->
            Good


declaratorId : Node -> Maybe Node
declaratorId declarator =
    case declarator.data of
        VariableDeclarator { id } ->
            Just id

        _ ->
            Nothing


addPattern : Node -> Exports -> State -> Step Exports
addPattern pattern =
    case pattern.data of
        Identifier name ->
            addExport name pattern.start

        ObjectPattern properties ->
            State.fold addPattern properties

        ArrayPattern elements ->
            State.fold addOptionalPattern elements

        Property { value } ->
            addPattern value

        AssignmentPattern { left } ->
            addPattern left

        RestElement argument ->
            addPattern argument

        _ ->
            Good


addOptionalPattern : Maybe Node -> Exports -> State -> Step Exports
addOptionalPattern pattern =
    case pattern of
        Just node ->
            addPattern node

        Nothing ->
            Good



-- IMPORTS


parseImport : State -> Step Node
parseImport ({ token } as state) =
    let
        parseClause after =
            if is StringToken after then
                Good [] after

            else
                parseImportClause after |> andThen (\specifiers -> expectContextual "from" >> map (\_ -> specifiers))
    in
    next state
        |> then_ parseClause
        |> andThen
            (\specifiers ->
                parseSource
                    >> andThen
                        (\( source, attributes ) ->
                            semicolon
                                >> then_ (finish token (ImportDeclaration { specifiers = specifiers, source = source, attributes = attributes }))
                        )
            )


parseImportClause : State -> Step (List Node)
parseImportClause state =
    if is Name state then
        parseImportedBinding state
            |> andThen (ImportDefaultSpecifier >> finish state.token)
            |> andThen
                (\specifier ->
                    Eat.ifEaten Comma (parseImportSpecifiers >> map ((::) specifier)) (Good [ specifier ])
                )

    else
        parseImportSpecifiers state


parseImportSpecifiers : State -> Step (List Node)
parseImportSpecifiers state =
    if is Star state then
        next state
            |> then_ (expectContextual "as")
            |> then_ parseImportedBinding
            |> andThen (ImportNamespaceSpecifier >> finish state.token)
            |> map List.singleton

    else
        parseBraced parseImportSpecifier [] state |> map List.reverse


parseImportedBinding : State -> Step Node
parseImportedBinding =
    parseIdentifier >> andThen (\local -> checkTarget Lexical local >> map (\_ -> local))


parseImportSpecifier : List Node -> State -> Step (List Node)
parseImportSpecifier specifiers ({ token } as state) =
    let
        parseLocal imported after =
            case ( isContextual "as" after, imported.data ) of
                ( True, _ ) ->
                    next after |> then_ parseIdentifier

                ( False, Identifier name ) ->
                    checkUnreserved name imported after |> map (\_ -> imported)

                ( False, _ ) ->
                    Good imported after
    in
    parseModuleName state
        |> andThen
            (\imported ->
                parseLocal imported
                    >> andThen
                        (\local ->
                            checkTarget Lexical local
                                >> then_ (finish token (ImportSpecifier { imported = imported, local = local }))
                        )
            )
        |> map (\specifier -> specifier :: specifiers)



-- SOURCES


{-| Parses the source of a module and its attributes.
-}
parseSource : State -> Step ( Node, List Node )
parseSource =
    parseString >> andThen (\source -> parseAttributes >> map (Tuple.pair source))


parseString : State -> Step Node
parseString state =
    if is StringToken state then
        parseLiteral state

    else
        unexpected state


{-| Parses `with { type: "json" }`, if it is there.
-}
parseAttributes : State -> Step (List Node)
parseAttributes state =
    if state.config.ecmaVersion >= 16 && is KwWith state then
        next state
            |> then_ (parseBraced parseAttribute ( [], Set.empty ))
            |> map (Tuple.first >> List.reverse)

    else
        Good [] state


parseAttribute : ( List Node, Set String ) -> State -> Step ( List Node, Set String )
parseAttribute ( attributes, keys ) ({ token } as state) =
    let
        parseKey =
            if is StringToken state then
                parseLiteral state

            else
                parseName state

        finishAttribute key value =
            if Set.member (nameOf key) keys then
                raise key.start ("Duplicate attribute key '" ++ nameOf key ++ "'")

            else
                finish token (ImportAttribute { key = key, value = value })
                    >> map (\attribute -> ( attribute :: attributes, Set.insert (nameOf key) keys ))
    in
    parseKey |> andThen (\key -> expect Colon >> then_ parseString >> andThen (finishAttribute key))



-- NAMES


{-| Parses the items of a list in braces.
-}
parseBraced : (a -> State -> Step a) -> a -> State -> Step a
parseBraced parseItem start =
    expect BraceL
        >> then_
            (commaSeparated { close = BraceR, allowTrailingComma = True } (\items -> parseItem items >> map Continue) start)


{-| Parses a name that may be a string.
-}
parseModuleName : State -> Step Node
parseModuleName state =
    if state.config.ecmaVersion >= 13 && is StringToken state then
        if hasLoneSurrogate 0 state.token.value then
            parseLiteral state
                |> andThen (\name -> raise name.start "An export name cannot include a lone surrogate.")

        else
            parseLiteral state

    else
        parseName state


hasLoneSurrogate : Int -> String -> Bool
hasLoneSurrogate index text =
    let
        code =
            Text.charAt index text
    in
    if code == Text.endOfText then
        False

    else
        (code >= 0xD800 && code <= 0xDFFF) || hasLoneSurrogate (index + Text.width code) text


nameOf : Node -> String
nameOf node =
    case node.data of
        Identifier name ->
            name

        LiteralExpression (StringLiteral value) _ ->
            value

        _ ->
            ""
