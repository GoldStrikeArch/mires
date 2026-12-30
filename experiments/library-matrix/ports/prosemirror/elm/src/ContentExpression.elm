module ContentExpression exposing (Expression(..), invalid, parse)

{-| The parser of content expressions such as `heading (paragraph | list)+`.
-}

import Array exposing (Array)
import Arrays
import Error exposing (Error(..))
import Model exposing (NodeType, NodeTypes)


type Expression
    = Name NodeType
    | Choice (Array Expression)
    | Sequence (Array Expression)
    | Plus Expression
    | Star Expression
    | Optional Expression
    | Repeated { min : Int, max : Maybe Int } Expression


{-| The tokens with the position of the next one, and whether the names so far are inline nodes.
-}
type alias State =
    { source : String, types : NodeTypes, tokens : Array String, position : Int, inline : Maybe Bool }


type alias Parsed a =
    Result Error ( a, State )


invalid : String -> String -> Result Error a
invalid source text =
    Err (RangeError (text ++ " (in content expression '" ++ source ++ "')"))


{-| There is no expression in an empty source.
-}
parse : NodeTypes -> String -> Result Error (Maybe Expression)
parse types source =
    let
        state =
            { source = source, types = types, tokens = tokenize source, position = 0, inline = Nothing }
    in
    if atEnd state then
        Ok Nothing

    else
        choice state
            |> Result.andThen
                (\( expression, rest ) ->
                    if atEnd rest then
                        Ok (Just expression)

                    else
                        invalid source "Unexpected trailing text"
                )


{-| The words, and all other characters one by one, without the white space.
-}
tokenize : String -> Array String
tokenize source =
    let
        add char ( word, tokens ) =
            if isWordCharacter char then
                ( String.cons char word, tokens )

            else if String.trim (String.fromChar char) == "" then
                ( "", endWord word tokens )

            else
                ( "", String.fromChar char :: endWord word tokens )

        endWord word tokens =
            if word == "" then
                tokens

            else
                word :: tokens

        ( first, others ) =
            String.foldr add ( "", [] ) source
    in
    Array.fromList (endWord first others)
isWordCharacter : Char -> Bool
isWordCharacter char =
    Char.isAlphaNum char || char == '_'


atEnd : State -> Bool
atEnd state =
    state.position == Array.length state.tokens


advance : State -> State
advance state =
    { state | position = state.position + 1 }


{-| Skips a token when it is the next one.
-}
eat : String -> State -> Maybe State
eat token state =
    if Array.get state.position state.tokens == Just token then
        Just (advance state)

    else
        Nothing


nextToken : State -> String
nextToken state =
    Maybe.withDefault "undefined" (Array.get state.position state.tokens)


choice : State -> Parsed Expression
choice =
    let
        options previous state =
            sequence state
                |> Result.andThen
                    (\( option, rest ) ->
                        case eat "|" rest of
                            Just more ->
                                options (Array.push option previous) more

                            Nothing ->
                                Ok ( oneOr Choice (Array.push option previous), rest )
                    )
    in
    options Array.empty


sequence : State -> Parsed Expression
sequence =
    let
        parts previous state =
            subscript state
                |> Result.andThen
                    (\( part, rest ) ->
                        if atEnd rest || nextToken rest == ")" || nextToken rest == "|" then
                            Ok ( oneOr Sequence (Array.push part previous), rest )

                        else
                            parts (Array.push part previous) rest
                    )
    in
    parts Array.empty


oneOr : (Array Expression -> Expression) -> Array Expression -> Expression
oneOr combine expressions =
    case ( Array.length expressions, Array.get 0 expressions ) of
        ( 1, Just only ) ->
            only

        _ ->
            combine expressions


subscript : State -> Parsed Expression
subscript state =
    Result.andThen suffixes (atom state)


suffixes : ( Expression, State ) -> Parsed Expression
suffixes ( expression, state ) =
    let
        continue rest =
            case Array.get state.position state.tokens of
                Just "+" ->
                    suffixes ( Plus expression, rest )

                Just "*" ->
                    suffixes ( Star expression, rest )

                Just "?" ->
                    suffixes ( Optional expression, rest )

                Just "{" ->
                    Result.andThen suffixes (repetition expression rest)

                _ ->
                    Ok ( expression, state )
    in
    continue (advance state)


repetition : Expression -> State -> Parsed Expression
repetition inner state =
    number state
        |> Result.andThen
            (\( min, afterMin ) ->
                case eat "," afterMin of
                    Just afterComma ->
                        if nextToken afterComma == "}" then
                            Ok ( { min = min, max = Nothing }, afterComma )

                        else
                            number afterComma
                                |> Result.map (\( max, rest ) -> ( { min = min, max = Just max }, rest ))

                    Nothing ->
                        Ok ( { min = min, max = Just min }, afterMin )
            )
        |> Result.andThen
            (\( range, rest ) ->
                case eat "}" rest of
                    Just end ->
                        Ok ( Repeated range inner, end )

                    Nothing ->
                        invalid state.source "Unclosed braced range"
            )


number : State -> Parsed Int
number state =
    case String.toInt (nextToken state) of
        Just value ->
            Ok ( value, advance state )

        Nothing ->
            invalid state.source ("Expected number, got '" ++ nextToken state ++ "'")


atom : State -> Parsed Expression
atom state =
    case eat "(" state of
        Just afterParen ->
            choice afterParen
                |> Result.andThen
                    (\( inner, rest ) ->
                        case eat ")" rest of
                            Just end ->
                                Ok ( inner, end )

                            Nothing ->
                                invalid state.source "Missing closing paren"
                    )

        Nothing ->
            if String.any (not << isWordCharacter) (nextToken state) then
                invalid state.source ("Unexpected token '" ++ nextToken state ++ "'")

            else
                names state


names : State -> Parsed Expression
names state =
    let
        types =
            resolveName (nextToken state) state.types

        rest =
            advance state

        add type_ inline =
            if inline == Nothing || inline == Just (Model.isInline type_) then
                Ok (Just (Model.isInline type_))

            else
                invalid state.source "Mixing inline and block content"
    in
    if Array.isEmpty types then
        invalid state.source ("No node type or group '" ++ nextToken state ++ "' found")

    else
        Arrays.foldResult add state.inline types
            |> Result.map (\inline -> ( oneOr Choice (Array.map Name types), { rest | inline = inline } ))


{-| The type with a name, or the types in the group with that name.
-}
resolveName : String -> NodeTypes -> Array NodeType
resolveName name types =
    case Model.nodeTypeNamed name types of
        Just type_ ->
            Array.fromList [ type_ ]

        Nothing ->
            Array.filter (\type_ -> Arrays.member name type_.groups) types.list
