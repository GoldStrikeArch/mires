module Program exposing (Parsed, parse)

{-| The entry of the parser.
-}

import Ast exposing (Data(..), Node, RegExp)
import Directives
import Eat exposing (is)
import Grammar
import Lookahead
import Modules
import Scope
import Set exposing (Set)
import State exposing (Comment, Config, State, Step(..), SyntaxError, andThen, finish, map, then_)
import Token exposing (Token(..))
import Tokenizer exposing (next)


type alias Parsed =
    { tree : Node, comments : List Comment, regExps : List RegExp }


parse : Config -> Result SyntaxError Parsed
parse config =
    let
        blank =
            State.initial config

        parsing =
            blank.parsing

        start =
            State.setParsing { parsing | strict = config.inModule || Lookahead.strictDirective 0 config } blank
    in
    case Tokenizer.nextToken (Tokenizer.initialSpace start) |> then_ (parseBody [] Set.empty) |> andThen (finishProgram start) of
        Good tree after ->
            Ok { tree = tree, comments = List.reverse after.parsing.comments, regExps = List.reverse after.parsing.regExps }

        Bad error ->
            Err error


{-| The program starts before its first token.
-}
finishProgram : State -> List Node -> State -> Step Node
finishProgram start body state =
    let
        ( sourceType, checkExports ) =
            if state.config.inModule then
                ( "module", Scope.checkUndefinedExports )

            else
                ( "script", State.pass )
    in
    checkExports state
        |> then_ next
        |> then_ (finish start.token (Program { sourceType = sourceType, body = Directives.adapt state.config body }))


parseBody : List Node -> Set String -> State -> Step (List Node)
parseBody statements exports state =
    if is Eof state then
        Good (List.reverse statements) state

    else
        case parseItem exports state of
            Good ( item, names ) after ->
                parseBody (item :: statements) names after

            Bad error ->
                Bad error


parseItem : Set String -> State -> Step ( Node, Set String )
parseItem exports state =
    let
        isExport =
            is KwExport state
    in
    if not (isExport || is KwImport state) || Lookahead.isImportExpression state then
        Grammar.parseStatement state |> map (\statement -> ( statement, exports ))

    else if not state.config.inModule then
        State.raise state.token.start "'import' and 'export' may appear only with 'sourceType: module'" state

    else if isExport then
        Modules.parseExport exports state

    else
        Modules.parseImport state |> map (\declaration -> ( declaration, exports ))
